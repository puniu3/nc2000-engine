#!/usr/bin/env python3
"""Offline end-to-end verification suite for the built `nc2000-bot` release binary.

Zero external network access and zero third-party Python dependencies.
Verifies:
  1. Release bundle integrity (`SHA256SUMS`, `manifest.json`, static ELF64 checks)
  2. Clean-room minimal container execution (`alpine`, `--network=none`, zero glibc/CA)
  3. CLI basics (`--version`, `--internal-selftest`, first-run template, `--internal-check-config`)
  4. Supervisor boot + local mock Discord Gateway WS handshake + `status.json` + `flock` + clean SIGTERM
  5. Updater pre-swap rejection & quarantine of broken candidate
  6. Updater atomic swap + in-place `execv` (same PID) + probation promotion
  7. Post-swap probation auto-rollback + bad-SHA quarantine + recovery
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import json
import os
import platform
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
EXPECTED_DISCORD_INTENTS = (1 << 0) | (1 << 9)


class TraceLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fp = open(path, "w", encoding="utf-8")

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S", time.gmtime())
        line = f"[{ts}] {msg}\n"
        with self._lock:
            self._fp.write(line)
            self._fp.flush()

    def close(self) -> None:
        with self._lock:
            self._fp.close()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_static_elf64(bin_path: Path) -> dict[str, Any]:
    raw = bin_path.read_bytes()
    if len(raw) < 64 or raw[:4] != b"\x7fELF":
        raise RuntimeError(f"{bin_path} is not an ELF binary")
    if raw[4] != 2 or raw[5] != 1:
        raise RuntimeError(f"expected ELF64 little-endian, got class={raw[4]} data={raw[5]}")
    e_machine = struct.unpack_from("<H", raw, 18)[0]
    if e_machine != 62:
        raise RuntimeError(f"expected EM_X86_64 (62), got {e_machine}")
    e_phoff = struct.unpack_from("<Q", raw, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
    if e_phentsize < 56 or e_phnum == 0 or e_phoff + e_phentsize * e_phnum > len(raw):
        raise RuntimeError("invalid ELF64 program header table")

    pt_loads: list[tuple[int, int, int]] = []
    pt_dynamics: list[tuple[int, int]] = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, _flags, p_offset, p_vaddr, _paddr, p_filesz, _memsz = struct.unpack_from(
            "<IIQQQQQ", raw, off
        )
        if p_offset + p_filesz > len(raw):
            raise RuntimeError(f"program header {i} extends past EOF")
        if p_type == 1:
            pt_loads.append((p_offset, p_vaddr, p_filesz))
        elif p_type == 2:
            pt_dynamics.append((p_offset, p_filesz))
        elif p_type == 3:
            interp = raw[p_offset : p_offset + p_filesz].rstrip(b"\x00").decode("ascii", "replace")
            raise RuntimeError(f"expected static binary without PT_INTERP, got {interp!r}")

    def vaddr_to_offset(vaddr: int) -> int | None:
        for p_offset, p_vaddr, p_filesz in pt_loads:
            if p_vaddr <= vaddr < p_vaddr + p_filesz:
                return p_offset + (vaddr - p_vaddr)
        return None

    needed: list[str] = []
    for dyn_off, dyn_sz in pt_dynamics:
        needed_offs: list[int] = []
        strtab_vaddr: int | None = None
        strsz: int | None = None
        pos = dyn_off
        end = dyn_off + dyn_sz
        while pos + 16 <= end:
            d_tag, d_val = struct.unpack_from("<qQ", raw, pos)
            pos += 16
            if d_tag == 0:
                break
            elif d_tag == 1:
                needed_offs.append(d_val)
            elif d_tag == 5:
                strtab_vaddr = d_val
            elif d_tag == 10:
                strsz = d_val
        strtab_off = vaddr_to_offset(strtab_vaddr) if strtab_vaddr is not None else None
        for noff in needed_offs:
            name = f"<DT_NEEDED:{noff}>"
            if strtab_off is not None:
                start = strtab_off + noff
                limit = min(len(raw), strtab_off + strsz) if strsz else len(raw)
                if 0 <= start < limit:
                    nul = raw.find(b"\x00", start, limit)
                    name = raw[start : (nul if nul != -1 else limit)].decode("utf-8", "replace")
            needed.append(name)

    if needed:
        raise RuntimeError(f"expected zero DT_NEEDED entries, got {needed}")
    return {"elf_class": "ELF64", "machine": "x86_64", "static": True, "size_bytes": len(raw)}


def check_dist_bundle(dist_dir: Path, trace: TraceLog) -> tuple[Path, dict[str, Any]]:
    required = ["nc2000-bot", "manifest.json", "SHA256SUMS", "BOT-BINARY-BOUNDARY.md"]
    for name in required:
        p = dist_dir / name
        if not p.is_file():
            raise RuntimeError(f"missing release artifact: {p}")

    bin_path = dist_dir / "nc2000-bot"
    os.chmod(bin_path, 0o755)
    actual_sha = sha256_file(bin_path)
    actual_size = bin_path.stat().st_size

    # Verify SHA256SUMS
    sums_lines = [
        l.strip()
        for l in (dist_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    checked_files: set[str] = set()
    for line in sums_lines:
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"malformed SHA256SUMS line: {line!r}")
        expected_h, fname = parts[0].strip().lower(), parts[1].strip()
        target_p = dist_dir / fname
        if not target_p.is_file():
            raise RuntimeError(f"SHA256SUMS references missing file: {fname}")
        got_h = sha256_file(target_p)
        if got_h != expected_h:
            raise RuntimeError(f"SHA256 mismatch for {fname}: expected {expected_h}, got {got_h}")
        checked_files.add(fname)
    for expected_name in ("BOT-BINARY-BOUNDARY.md", "manifest.json", "nc2000-bot"):
        if expected_name not in checked_files:
            raise RuntimeError(f"SHA256SUMS missing entry for {expected_name}")

    # Verify manifest.json
    manifest = json.loads((dist_dir / "manifest.json").read_text(encoding="utf-8"))
    if not str(manifest.get("schema", "")).startswith("nc2000-bot-release-v"):
        raise RuntimeError(f"unexpected manifest schema: {manifest.get('schema')!r}")
    if manifest.get("binary") != "nc2000-bot":
        raise RuntimeError(f"unexpected manifest binary: {manifest.get('binary')!r}")
    if str(manifest.get("sha256", "")).lower() != actual_sha:
        raise RuntimeError("manifest sha256 does not match nc2000-bot")
    if manifest.get("size_bytes") != actual_size:
        raise RuntimeError(
            f"manifest size_bytes mismatch: expected {actual_size}, got {manifest.get('size_bytes')}"
        )
    if manifest.get("static") is not True or manifest.get("needed_libs") != []:
        raise RuntimeError("manifest does not declare a 100% static binary")
    if not isinstance(manifest.get("commit_timestamp"), int) or manifest["commit_timestamp"] <= 0:
        raise RuntimeError(f"invalid manifest commit_timestamp: {manifest.get('commit_timestamp')!r}")

    elf_info = None
    with open(bin_path, "rb") as f:
        magic = f.read(4)
    if magic == b"\x7fELF":
        elf_info = verify_static_elf64(bin_path)
    trace.log(f"bundle ok: sha={actual_sha[:12]} size={actual_size} elf={elf_info}")
    return bin_path, manifest


def check_container(
    dist_dir: Path, manifest: dict[str, Any] | None, image: str, trace: TraceLog
) -> dict[str, Any]:
    script = r"""
set -eu
mkdir -p /tmp/work
cp /dist/nc2000-bot /tmp/work/nc2000-bot
chmod 0755 /tmp/work/nc2000-bot

VER="$(/tmp/work/nc2000-bot --version)"
SELF="$(/tmp/work/nc2000-bot --internal-selftest 256)"

# First-run bootstrap should create nc2000-bot.json and exit 0
(cd /tmp/work && /tmp/work/nc2000-bot >/tmp/work/bootstrap.out 2>&1)
test -f /tmp/work/nc2000-bot.json

# Empty token template must be rejected by --internal-check-config
if /tmp/work/nc2000-bot --internal-check-config --config /tmp/work/nc2000-bot.json >/dev/null 2>&1; then
  echo "ERROR: empty token config was unexpectedly accepted" >&2
  exit 1
fi

# Valid offline config must be accepted
cat >/tmp/work/valid.json <<'EOF'
{
  "log_dir": "/tmp/work/logs",
  "discord": {
    "token": "offline-container-test-token"
  }
}
EOF
CFG_OK="$(/tmp/work/nc2000-bot --internal-check-config --config /tmp/work/valid.json)"

printf 'VERSION_JSON=%s\n' "$VER"
printf 'SELFTEST_JSON=%s\n' "$SELF"
printf 'CONFIG_JSON=%s\n' "$CFG_OK"
"""
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "-v",
        f"{dist_dir.resolve()}:/dist:ro",
        image,
        "/bin/sh",
        "-c",
        script,
    ]
    trace.log(f"running container check: {' '.join(cmd[:6])} {image}")
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    trace.log(f"container rc={res.returncode} stdout={res.stdout.strip()} stderr={res.stderr.strip()}")
    if res.returncode != 0:
        raise RuntimeError(
            f"container check failed in {image} (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
        )
    parsed: dict[str, Any] = {}
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k in ("VERSION_JSON", "SELFTEST_JSON", "CONFIG_JSON"):
                parsed[k] = json.loads(v)
    ver = parsed.get("VERSION_JSON") or {}
    selftest = parsed.get("SELFTEST_JSON") or {}
    cfg_ok = parsed.get("CONFIG_JSON") or {}
    if selftest.get("ok") is not True:
        raise RuntimeError(f"container selftest not ok: {selftest}")
    if cfg_ok.get("ok") is not True or cfg_ok.get("discord_enabled") is not True:
        raise RuntimeError(f"container check-config not ok: {cfg_ok}")
    if manifest is not None:
        if ver.get("binary_sha256") != manifest.get("sha256"):
            raise RuntimeError("container --version binary_sha256 disagrees with manifest.json")
        if ver.get("target") != manifest.get("target"):
            raise RuntimeError("container --version target disagrees with manifest.json")
    return {
        "image": image,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "castle_iters_per_sec": selftest.get("castle_iters_per_sec"),
    }


def check_host_cli(
    bin_path: Path, manifest: dict[str, Any] | None, trace: TraceLog
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="nc2000-verify-cli-") as td:
        work = Path(td)
        exe = work / "nc2000-bot"
        shutil.copy2(bin_path, exe)
        os.chmod(exe, 0o755)

        ver_res = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=30)
        if ver_res.returncode != 0:
            raise RuntimeError(f"--version failed: {ver_res.stderr}")
        ver = json.loads(ver_res.stdout)
        if manifest is not None and ver.get("binary_sha256") != manifest.get("sha256"):
            raise RuntimeError("--version binary_sha256 disagrees with manifest.json")

        st_res = subprocess.run(
            [str(exe), "--internal-selftest", "256"], capture_output=True, text=True, timeout=60
        )
        if st_res.returncode != 0:
            raise RuntimeError(f"--internal-selftest failed: {st_res.stderr}")
        selftest = json.loads(st_res.stdout)
        if selftest.get("ok") is not True:
            raise RuntimeError(f"--internal-selftest not ok: {selftest}")

        # First-run bootstrap
        boot_res = subprocess.run(
            [str(exe)], cwd=work, capture_output=True, text=True, timeout=30
        )
        tpl = work / "nc2000-bot.json"
        if boot_res.returncode != 0 or not tpl.is_file():
            raise RuntimeError(
                f"first-run bootstrap failed (rc={boot_res.returncode}, exists={tpl.is_file()}): {boot_res.stderr}"
            )

        # Reject empty token template
        bad_cfg = subprocess.run(
            [str(exe), "--internal-check-config", "--config", str(tpl)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if bad_cfg.returncode == 0:
            raise RuntimeError("--internal-check-config unexpectedly accepted empty token template")

        # Accept valid config
        valid_cfg = work / "valid.json"
        valid_cfg.write_text(
            json.dumps({"log_dir": str(work / "logs"), "discord": {"token": "offline-test-token"}}),
            encoding="utf-8",
        )
        ok_cfg = subprocess.run(
            [str(exe), "--internal-check-config", "--config", str(valid_cfg)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if ok_cfg.returncode != 0:
            raise RuntimeError(f"--internal-check-config rejected valid config: {ok_cfg.stderr}")
        cfg_json = json.loads(ok_cfg.stdout)
        if cfg_json.get("ok") is not True or cfg_json.get("discord_enabled") is not True:
            raise RuntimeError(f"unexpected check-config output: {cfg_json}")

        trace.log(f"host cli ok: policy={ver.get('policy_epoch')} iters/s={selftest.get('castle_iters_per_sec')}")
        return {
            "version": ver,
            "castle_iters_per_sec": selftest.get("castle_iters_per_sec"),
        }


# ---------------------------------------------------------------------------
# Pure-Python RFC 6455 Mock Discord Gateway WebSocket Server
# ---------------------------------------------------------------------------


def _ws_recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = conn.recv(n - len(buf))
        except socket.timeout:
            return None
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _ws_read_frame(conn: socket.socket) -> tuple[int, bytes] | None:
    hdr = _ws_recv_exact(conn, 2)
    if hdr is None:
        return None
    b1, b2 = hdr[0], hdr[1]
    opcode = b1 & 0x0F
    masked = (b2 & 0x80) != 0
    length = b2 & 0x7F
    if length == 126:
        ext = _ws_recv_exact(conn, 2)
        if ext is None:
            return None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = _ws_recv_exact(conn, 8)
        if ext is None:
            return None
        length = struct.unpack("!Q", ext)[0]
    mask_key = _ws_recv_exact(conn, 4) if masked else b""
    if masked and mask_key is None:
        return None
    payload = _ws_recv_exact(conn, length) if length > 0 else b""
    if payload is None:
        return None
    if masked and mask_key:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return opcode, payload


def _ws_send_frame(conn: socket.socket, opcode: int, payload: bytes) -> None:
    header = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    conn.sendall(bytes(header) + payload)


def _ws_send_json(conn: socket.socket, obj: Any) -> None:
    _ws_send_frame(conn, 0x1, json.dumps(obj).encode("utf-8"))


class MockDiscordGateway:
    """Minimal local RFC 6455 Discord Gateway v10 mock."""

    def __init__(self, trace: TraceLog, close_code_by_conn: dict[int, int] | None = None) -> None:
        self.trace = trace
        self.close_code_by_conn = close_code_by_conn or {}
        self._lock = threading.Lock()
        self.identifies: list[dict[str, Any]] = []
        self.ready_count = 0
        self.conn_count = 0
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._threads: list[threading.Thread] = []
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                self.conn_count += 1
                idx = self.conn_count
            t = threading.Thread(target=self._handle_conn, args=(conn, idx), daemon=True)
            self._threads.append(t)
            t.start()

    def _handle_conn(self, conn: socket.socket, conn_idx: int) -> None:
        try:
            conn.settimeout(5.0)
            req = bytearray()
            while b"\r\n\r\n" not in req and len(req) < 16384:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                req.extend(chunk)
            header_text = req.decode("iso-8859-1", errors="replace")
            ws_key = None
            for line in header_text.split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    ws_key = line.split(":", 1)[1].strip()
                    break
            if not ws_key:
                return
            accept = base64.b64encode(
                hashlib.sha1((ws_key + WS_MAGIC_GUID).encode("ascii")).digest()
            ).decode("ascii")
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            )
            conn.sendall(resp.encode("ascii"))

            # Send HELLO (op 10)
            _ws_send_json(conn, {"op": 10, "d": {"heartbeat_interval": 30000}})
            conn.settimeout(0.5)

            while not self._stop.is_set():
                frame = _ws_read_frame(conn)
                if frame is None:
                    continue
                opcode, payload = frame
                if opcode == 0x8:  # Close
                    try:
                        _ws_send_frame(conn, 0x8, struct.pack("!H", 1000))
                    except OSError:
                        pass
                    return
                if opcode == 0x9:  # Ping
                    _ws_send_frame(conn, 0xA, payload)
                    continue
                if opcode != 0x1:
                    continue
                pkt = json.loads(payload.decode("utf-8"))
                op = pkt.get("op")
                if op == 1:  # Heartbeat
                    _ws_send_json(conn, {"op": 11})
                elif op == 2:  # IDENTIFY
                    d = pkt.get("d") or {}
                    with self._lock:
                        self.identifies.append(d)
                    self.trace.log(
                        f"mock-ws conn#{conn_idx} IDENTIFY intents={d.get('intents')} "
                        f"presence={(d.get('presence') or {}).get('activities')}"
                    )
                    forced_close = self.close_code_by_conn.get(conn_idx)
                    if forced_close is not None:
                        self.trace.log(f"mock-ws conn#{conn_idx} closing with code={forced_close}")
                        _ws_send_frame(
                            conn, 0x8, struct.pack("!H", forced_close) + b"simulated failure"
                        )
                        return
                    _ws_send_json(
                        conn,
                        {
                            "op": 0,
                            "t": "READY",
                            "s": 1,
                            "d": {
                                "v": 10,
                                "user": {"id": "900000000000000001", "username": "MockBot"},
                                "session_id": f"mock-session-{conn_idx}",
                                "resume_gateway_url": self.url,
                            },
                        },
                    )
                    with self._lock:
                        self.ready_count += 1
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def wait_for_ready(self, min_count: int, timeout_s: float = 15.0) -> None:
        dl = time.monotonic() + timeout_s
        while time.monotonic() < dl:
            with self._lock:
                if self.ready_count >= min_count:
                    return
            time.sleep(0.05)
        raise RuntimeError(f"timed out waiting for mock Discord READY count >= {min_count} (got {self.ready_count})")

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._accept_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Local HTTP Mock Release Server
# ---------------------------------------------------------------------------


class MockReleaseServer:
    def __init__(self, files: dict[str, bytes], trace: TraceLog) -> None:
        self.files = dict(files)
        self.trace = trace
        self.requests: list[str] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                name = self.path.lstrip("/").split("?", 1)[0]
                with parent._lock:
                    parent.requests.append(name)
                    body = parent.files.get(name)
                if body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                ctype = "application/json" if name.endswith(".json") else "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                parent.trace.log(f"mock-http {fmt % args}")

        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self._httpd.allow_reuse_address = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Process & Candidate Helpers
# ---------------------------------------------------------------------------


def make_distinct_candidate(src_bin: Path, dst_bin: Path, marker: bytes) -> tuple[str, int]:
    """Produce a runnable copy of `nc2000-bot` with a distinct SHA-256."""
    raw = src_bin.read_bytes()
    if raw[:4] == b"\x7fELF":
        dst_bin.write_bytes(raw + marker)
        os.chmod(dst_bin, 0o755)
    elif platform.system() == "Darwin":
        # Mach-O on Apple Silicon forbids trailing bytes past the code signature;
        # ad-hoc re-signing with a unique identifier changes the binary SHA-256 cleanly.
        shutil.copy2(src_bin, dst_bin)
        os.chmod(dst_bin, 0o755)
        ident = "nc2000.verify." + hashlib.sha256(marker).hexdigest()[:12]
        subprocess.run(
            ["codesign", "-s", "-", "--force", "-i", ident, str(dst_bin)],
            check=True,
            capture_output=True,
        )
    else:
        dst_bin.write_bytes(raw + marker)
        os.chmod(dst_bin, 0o755)
    return sha256_file(dst_bin), dst_bin.stat().st_size


def stop_proc(proc: subprocess.Popen[bytes], timeout_s: float = 12.0) -> int:
    if proc.poll() is not None:
        return proc.returncode
    proc.send_signal(signal.SIGTERM)
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        return proc.wait(timeout=5.0)


def wait_until(desc: str, pred: Any, timeout_s: float = 20.0, interval_s: float = 0.1) -> Any:
    dl = time.monotonic() + timeout_s
    while time.monotonic() < dl:
        val = pred()
        if val:
            return val
        time.sleep(interval_s)
    raise RuntimeError(f"timed out waiting for: {desc}")


def read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def make_config(work: Path, token: str = "mock-offline-token") -> Path:
    cfg_path = work / "nc2000-bot.json"
    cfg_path.write_text(
        json.dumps(
            {
                "log_dir": str(work / "logs"),
                "discord": {
                    "token": token,
                    "channel_id": "100000000000000001",
                    "room": "N",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cfg_path


def launch_supervisor(
    exe: Path, cfg: Path, env_extra: dict[str, str], stderr_path: Path
) -> subprocess.Popen[bytes]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(exe.parent),
        # Keep offline verification hermetic: never allow REST profile PATCHes or
        # Refuge Google Sheet sync to hit live external services.
        "NC2000_DISCORD_API_BASE": "http://127.0.0.1:1/api/v10",
        "NC2000_DISABLE_REFUGE_SYNC": "1",
    }
    env.update(env_extra)
    stderr_fp = open(stderr_path, "wb")
    proc = subprocess.Popen(
        [str(exe), "--config", str(cfg)],
        cwd=exe.parent,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=stderr_fp,
    )
    stderr_fp.close()
    return proc


# ---------------------------------------------------------------------------
# E2E Verification Cases
# ---------------------------------------------------------------------------


def check_supervisor_boot(bin_path: Path, ver: dict[str, Any], trace: TraceLog) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="nc2000-verify-boot-") as td:
        work = Path(td)
        exe = work / "nc2000-bot"
        shutil.copy2(bin_path, exe)
        os.chmod(exe, 0o755)
        cfg = make_config(work, token="verify-boot-token")
        stderr_log = work / "supervisor.stderr"

        gw = MockDiscordGateway(trace)
        proc = None
        try:
            proc = launch_supervisor(
                exe,
                cfg,
                {
                    "NC2000_DISABLE_AUTO_UPDATE": "1",
                    "NC2000_DISCORD_GATEWAY_URL": gw.url,
                },
                stderr_log,
            )
            gw.wait_for_ready(1, timeout_s=15.0)
            status = wait_until(
                "logs/status.json",
                lambda: read_json_if_exists(work / "logs" / "status.json"),
                timeout_s=10.0,
            )
            if status.get("discord_enabled") is not True:
                raise RuntimeError(f"status.json discord_enabled != true: {status}")
            if (status.get("version") or {}).get("binary_sha256") != ver.get("binary_sha256"):
                raise RuntimeError("status.json binary_sha256 mismatch")

            # Verify IDENTIFY payload
            ident = gw.identifies[0]
            if ident.get("token") != "verify-boot-token":
                raise RuntimeError("IDENTIFY token mismatch")
            if ident.get("intents") != EXPECTED_DISCORD_INTENTS:
                raise RuntimeError(f"unexpected intents: {ident.get('intents')}")
            acts = (ident.get("presence") or {}).get("activities") or []
            presence_name = acts[0].get("name") if acts else ""
            presence_state = acts[0].get("state") if acts else ""
            presence_type = acts[0].get("type") if acts else None
            policy_epoch = str(ver.get("policy_epoch") or "")
            short_policy = (
                policy_epoch[len("policy-") :]
                if policy_epoch.startswith("policy-")
                else policy_epoch
            )
            expected_presence = f"AlphaRed {short_policy} | 待機中"
            if (
                presence_type != 4
                or presence_name != expected_presence
                or presence_state != expected_presence
            ):
                raise RuntimeError(
                    f"unexpected presence activity: type={presence_type!r} name={presence_name!r} state={presence_state!r}"
                )

            # Verify single-instance flock rejects second concurrent launch
            dup_stderr = work / "dup.stderr"
            dup = launch_supervisor(
                exe,
                cfg,
                {
                    "NC2000_DISABLE_AUTO_UPDATE": "1",
                    "NC2000_DISCORD_GATEWAY_URL": gw.url,
                },
                dup_stderr,
            )
            try:
                dup_rc = dup.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                dup.kill()
                dup.wait()
                raise RuntimeError("second concurrent nc2000-bot instance was not rejected by flock")
            if dup_rc == 0:
                raise RuntimeError("second concurrent nc2000-bot exited 0 instead of failing lock check")

            rc = stop_proc(proc)
            proc = None
            if rc != 0:
                raise RuntimeError(
                    f"supervisor did not exit cleanly on SIGTERM (rc={rc}): {stderr_log.read_text(errors='replace')}"
                )
            trace.log(f"supervisor_boot ok: presence={presence_name!r}")
            return {"ok": True, "presence": presence_name}
        finally:
            if proc is not None:
                stop_proc(proc)
            gw.close()


def check_update_reject_bad(
    bin_path: Path, ver: dict[str, Any], orig_commit_ts: int, trace: TraceLog
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="nc2000-verify-badcand-") as td:
        work = Path(td)
        exe = work / "nc2000-bot"
        shutil.copy2(bin_path, exe)
        os.chmod(exe, 0o755)
        orig_sha = sha256_file(exe)
        cfg = make_config(work)
        stderr_log = work / "supervisor.stderr"

        bad_bytes = b"#!/bin/sh\nexit 1\n"
        bad_sha = hashlib.sha256(bad_bytes).hexdigest()
        manifest = {
            "schema": "nc2000-bot-release-v2",
            "binary": "nc2000-bot",
            "size_bytes": len(bad_bytes),
            "sha256": bad_sha,
            "engine_git_sha": "deadbeef",
            "commit_timestamp": max(orig_commit_ts, int(time.time())) + 3600,
            "target": ver["target"],
        }

        gw = MockDiscordGateway(trace)
        httpd = MockReleaseServer(
            {"manifest.json": json.dumps(manifest).encode("utf-8"), "nc2000-bot": bad_bytes},
            trace,
        )
        proc = None
        try:
            proc = launch_supervisor(
                exe,
                cfg,
                {
                    "NC2000_DISCORD_GATEWAY_URL": gw.url,
                    "NC2000_UPDATE_BASE_URL": httpd.base_url,
                    "NC2000_UPDATE_INITIAL_DELAY_SECS": "1",
                    "NC2000_UPDATE_CHECK_SECS": "1",
                },
                stderr_log,
            )
            gw.wait_for_ready(1, timeout_s=15.0)
            state_path = work / ".nc2000-bot.state.json"

            def quarantined() -> bool:
                st = read_json_if_exists(state_path)
                return st is not None and bad_sha in (st.get("bad_shas") or [])

            wait_until("bad candidate quarantine in state.json", quarantined, timeout_s=20.0)
            if sha256_file(exe) != orig_sha:
                raise RuntimeError("broken candidate modified on-disk binary despite failing selftest")
            if (work / "nc2000-bot.prev").exists():
                raise RuntimeError("nc2000-bot.prev should not exist when pre-swap gate rejected candidate")

            rc = stop_proc(proc)
            proc = None
            if rc != 0:
                raise RuntimeError(f"clean stop failed (rc={rc}): {stderr_log.read_text(errors='replace')}")
            trace.log(f"update_reject_bad ok: quarantined={bad_sha[:12]}")
            return {"ok": True, "quarantined_sha": bad_sha[:12]}
        finally:
            if proc is not None:
                stop_proc(proc)
            httpd.close()
            gw.close()


def check_update_promote(
    bin_path: Path, ver: dict[str, Any], orig_commit_ts: int, trace: TraceLog
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="nc2000-verify-promote-") as td:
        work = Path(td)
        exe = work / "nc2000-bot"
        shutil.copy2(bin_path, exe)
        os.chmod(exe, 0o755)
        orig_sha = sha256_file(exe)
        cfg = make_config(work)
        stderr_log = work / "supervisor.stderr"

        cand_path = work / "candidate.bin"
        cand_sha, cand_size = make_distinct_candidate(bin_path, cand_path, b"\n#nc2000-promote\n")
        assert cand_sha != orig_sha
        manifest = {
            "schema": "nc2000-bot-release-v2",
            "binary": "nc2000-bot",
            "size_bytes": cand_size,
            "sha256": cand_sha,
            "engine_git_sha": ver.get("engine_git_sha", "test"),
            "commit_timestamp": max(orig_commit_ts, int(time.time())) + 3600,
            "target": ver["target"],
        }

        gw = MockDiscordGateway(trace)
        httpd = MockReleaseServer(
            {
                "manifest.json": json.dumps(manifest).encode("utf-8"),
                "nc2000-bot": cand_path.read_bytes(),
            },
            trace,
        )
        proc = None
        try:
            proc = launch_supervisor(
                exe,
                cfg,
                {
                    "NC2000_DISCORD_GATEWAY_URL": gw.url,
                    "NC2000_UPDATE_BASE_URL": httpd.base_url,
                    "NC2000_UPDATE_INITIAL_DELAY_SECS": "1",
                    "NC2000_UPDATE_CHECK_SECS": "2",
                    "NC2000_HEALTH_PROMOTE_SECS": "3",
                },
                stderr_log,
            )
            orig_pid = proc.pid
            gw.wait_for_ready(1, timeout_s=15.0)

            # Wait for swap + execv (2nd READY) + probation promotion (pending_update cleared)
            wait_until(
                "on-disk binary swapped to candidate",
                lambda: sha256_file(exe) == cand_sha,
                timeout_s=30.0,
            )
            gw.wait_for_ready(2, timeout_s=20.0)

            state_path = work / ".nc2000-bot.state.json"

            def promoted() -> bool:
                st = read_json_if_exists(state_path)
                return st is not None and st.get("pending_update") is None

            wait_until("probation promotion (pending_update == null)", promoted, timeout_s=20.0)
            if proc.poll() is not None:
                raise RuntimeError(f"supervisor exited unexpectedly during promotion (rc={proc.returncode})")
            if proc.pid != orig_pid:
                raise RuntimeError("PID changed across in-place execv")
            prev = work / "nc2000-bot.prev"
            if not prev.is_file() or sha256_file(prev) != orig_sha:
                raise RuntimeError("nc2000-bot.prev missing or does not match original binary")

            rc = stop_proc(proc)
            proc = None
            if rc != 0:
                raise RuntimeError(f"clean stop after promotion failed (rc={rc}): {stderr_log.read_text(errors='replace')}")
            trace.log(f"update_promote ok: {orig_sha[:12]} -> {cand_sha[:12]} pid={orig_pid}")
            return {"ok": True, "from_sha": orig_sha[:12], "to_sha": cand_sha[:12]}
        finally:
            if proc is not None:
                stop_proc(proc)
            httpd.close()
            gw.close()


def check_update_rollback(
    bin_path: Path, ver: dict[str, Any], orig_commit_ts: int, trace: TraceLog
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="nc2000-verify-rollback-") as td:
        work = Path(td)
        exe = work / "nc2000-bot"
        shutil.copy2(bin_path, exe)
        os.chmod(exe, 0o755)
        orig_sha = sha256_file(exe)
        cfg = make_config(work)
        stderr_log = work / "supervisor.stderr"

        cand_path = work / "candidate-unhealthy.bin"
        cand_sha, cand_size = make_distinct_candidate(bin_path, cand_path, b"\n#nc2000-rollback\n")
        assert cand_sha != orig_sha
        manifest = {
            "schema": "nc2000-bot-release-v2",
            "binary": "nc2000-bot",
            "size_bytes": cand_size,
            "sha256": cand_sha,
            "engine_git_sha": ver.get("engine_git_sha", "test"),
            "commit_timestamp": max(orig_commit_ts, int(time.time())) + 7200,
            "target": ver["target"],
        }

        # Connection #1 (orig) -> READY
        # Connection #2 (candidate during probation) -> fatal Discord close 4013 -> worker.unhealthy -> auto rollback!
        # Connection #3 (restored orig) -> READY
        gw = MockDiscordGateway(trace, close_code_by_conn={2: 4013})
        httpd = MockReleaseServer(
            {
                "manifest.json": json.dumps(manifest).encode("utf-8"),
                "nc2000-bot": cand_path.read_bytes(),
            },
            trace,
        )
        proc = None
        try:
            proc = launch_supervisor(
                exe,
                cfg,
                {
                    "NC2000_DISCORD_GATEWAY_URL": gw.url,
                    "NC2000_UPDATE_BASE_URL": httpd.base_url,
                    "NC2000_UPDATE_INITIAL_DELAY_SECS": "1",
                    "NC2000_UPDATE_CHECK_SECS": "2",
                    "NC2000_HEALTH_PROMOTE_SECS": "15",
                },
                stderr_log,
            )
            orig_pid = proc.pid
            gw.wait_for_ready(1, timeout_s=15.0)

            state_path = work / ".nc2000-bot.state.json"

            def rolled_back() -> bool:
                st = read_json_if_exists(state_path)
                return (
                    st is not None
                    and st.get("pending_update") is None
                    and cand_sha in (st.get("bad_shas") or [])
                    and sha256_file(exe) == orig_sha
                )

            wait_until("automatic rollback & quarantine", rolled_back, timeout_s=35.0)
            # Restored binary must reconnect cleanly (ready_count == 2: conn #1 and conn #3)
            gw.wait_for_ready(2, timeout_s=20.0)
            # Wait past one updater poll interval to verify quarantined SHA is not re-applied
            time.sleep(2.5)
            if proc.poll() is not None:
                raise RuntimeError(f"supervisor exited after rollback (rc={proc.returncode})")
            if proc.pid != orig_pid:
                raise RuntimeError("PID changed across rollback execv")
            if sha256_file(exe) != orig_sha:
                raise RuntimeError("quarantined candidate was unexpectedly re-installed")

            rc = stop_proc(proc)
            proc = None
            if rc != 0:
                raise RuntimeError(f"clean stop after rollback failed (rc={rc}): {stderr_log.read_text(errors='replace')}")
            trace.log(f"update_rollback ok: restored={orig_sha[:12]} quarantined={cand_sha[:12]}")
            return {"ok": True, "restored_sha": orig_sha[:12], "quarantined_sha": cand_sha[:12]}
        finally:
            if proc is not None:
                stop_proc(proc)
            httpd.close()
            gw.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline E2E verifier for nc2000-bot release binary")
    ap.add_argument("--dist-dir", type=Path, help="Release bundle directory (nc2000-bot + manifest.json + SHA256SUMS)")
    ap.add_argument("--bin", type=Path, help="Standalone nc2000-bot binary path (skip bundle manifest/SHA256SUMS check)")
    ap.add_argument("--container-image", type=str, default=None, help="Run clean-room Docker check inside this image (e.g. alpine:3.21)")
    ap.add_argument("--skip-host-exec", action="store_true", help="Skip native host execution checks (e.g. when checking Linux ELF from macOS)")
    ap.add_argument("--log-file", type=Path, default=Path("/tmp/nc2000-verify-bot-release.log"), help="Detailed trace log path")
    args = ap.parse_args()

    if not args.dist_dir and not args.bin:
        args.dist_dir = Path("dist/nc2000-bot-linux-x86_64-musl")

    trace = TraceLog(args.log_file)
    t0 = time.monotonic()
    results: dict[str, Any] = {}
    try:
        manifest: dict[str, Any] | None = None
        if args.dist_dir:
            bin_path, manifest = check_dist_bundle(args.dist_dir, trace)
            results["bundle"] = {"ok": True, "sha256": manifest["sha256"][:12], "size_bytes": manifest["size_bytes"]}
        else:
            bin_path = args.bin
            if not bin_path.is_file():
                raise RuntimeError(f"binary not found: {bin_path}")

        if args.container_image:
            if not args.dist_dir:
                raise RuntimeError("--container-image requires --dist-dir")
            results["container"] = check_container(args.dist_dir, manifest, args.container_image, trace)

        if not args.skip_host_exec:
            cli_res = check_host_cli(bin_path, manifest, trace)
            ver = cli_res["version"]
            results["cli"] = {"ok": True, "castle_iters_per_sec": cli_res["castle_iters_per_sec"]}
            orig_commit_ts = int(manifest["commit_timestamp"]) if manifest else int(time.time())
            results["supervisor_boot"] = check_supervisor_boot(bin_path, ver, trace)
            results["update_reject_bad"] = check_update_reject_bad(bin_path, ver, orig_commit_ts, trace)
            results["update_promote"] = check_update_promote(bin_path, ver, orig_commit_ts, trace)
            results["update_rollback"] = check_update_rollback(bin_path, ver, orig_commit_ts, trace)

        summary = {
            "ok": True,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "log_file": str(args.log_file),
            "checks": results,
        }
        print(json.dumps(summary))
        return 0
    except Exception as exc:
        trace.log(f"FAILED: {exc}")
        summary = {
            "ok": False,
            "error": str(exc),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "log_file": str(args.log_file),
            "checks": results,
        }
        print(json.dumps(summary))
        print(f"error: {exc} (see {args.log_file})", file=sys.stderr)
        return 1
    finally:
        trace.close()


if __name__ == "__main__":
    raise SystemExit(main())
