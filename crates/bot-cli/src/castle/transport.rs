//! Thin HTTP/1.0 TCP transport + `CastleTransport` dependency-injection boundary
//! for Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`).
//!
//! All HTTP framing, chunked decoding, EUC-JP decoding, origin validation, and `PD0`
//! 26-field cookie encoding live in the standalone `castle-wire` crate.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use castle_wire::{
    decode_http, encode_pd0_cookie, http_origin, HttpOp, HttpWire, TeamSlotSpec, Vocab, WireError,
};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::validate::Learnsets;
use url::Url;

use crate::teams::canonicalize_sets;

const MAX_HTTP_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_TIMEOUT_MS: u64 = 10_000;

/// Minimal synchronous wire transport executed by the thin Castle runner.
///
/// Production code uses [`PbsTcpTransport`]; integration tests implement this trait
/// directly without any `#[path = ...]` module-substitution hacks.
pub trait CastleTransport {
    fn set_cookie(&mut self, url_str: &str, name: &str, value: &str) -> Result<(), String>;
    fn get(&mut self, url_str: &str) -> Result<HttpWire, String>;
    fn post_raw(
        &mut self,
        url_str: &str,
        body: &str,
        max_attempts: u32,
    ) -> Result<HttpWire, String>;

    fn execute(&mut self, op: &HttpOp, max_attempts: u32) -> Result<HttpWire, String> {
        match op {
            HttpOp::Get { url } => self.get(url),
            HttpOp::PostForm {
                url, encoded_body, ..
            } => self.post_raw(url, encoded_body, max_attempts),
            HttpOp::PostRaw { url, body } => self.post_raw(url, body, max_attempts),
            HttpOp::Wait { reason } => {
                Err(format!("cannot execute Wait({reason:?}) over CastleTransport"))
            }
        }
    }
}

/// Origin-scoped HTTP/1.0 TCP client delegating response parsing strictly to `castle_wire::decode_http`.
#[derive(Clone, Debug, Default)]
pub struct PbsTcpTransport {
    cookies: BTreeMap<(String, u16), BTreeMap<String, String>>,
}

impl PbsTcpTransport {
    pub fn new() -> Self {
        Self::default()
    }

    fn cookie_header(&self, origin: &(String, u16)) -> String {
        self.cookies
            .get(origin)
            .map(|jar| {
                jar.iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect::<Vec<_>>()
                    .join("; ")
            })
            .unwrap_or_default()
    }

    fn ingest_set_cookie(&mut self, origin: &(String, u16), raw: &str) {
        let first = raw.split(';').next().unwrap_or("").trim();
        if let Some((k, v)) = first.split_once('=') {
            let k = k.trim();
            if !k.is_empty() {
                self.cookies
                    .entry(origin.clone())
                    .or_default()
                    .insert(k.to_string(), v.trim().to_string());
            }
        }
    }

    fn request(
        &mut self,
        url_str: &str,
        method: &str,
        body: Option<&str>,
        max_attempts: u32,
        timeout_ms: u64,
    ) -> Result<HttpWire, String> {
        let origin = http_origin(url_str).map_err(|e| e.to_string())?;
        let parsed = Url::parse(url_str).map_err(|e| format!("bad url `{url_str}`: {e}"))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| format!("missing host in `{url_str}`"))?;
        let port = origin.1;
        let req_path = match parsed.query() {
            Some(q) => format!("{}?{q}", parsed.path()),
            None => parsed.path().to_string(),
        };
        let host_header = match parsed.port() {
            Some(p) => format!("{host}:{p}"),
            None => host.to_string(),
        };

        let mut last_err = String::new();
        for attempt in 1..=max_attempts.max(1) {
            match self.request_once(
                &origin,
                &host_header,
                host,
                port,
                method,
                &req_path,
                body,
                timeout_ms,
            ) {
                Ok(wire) => return Ok(wire),
                Err((non_retryable, msg)) => {
                    last_err = msg;
                    if non_retryable {
                        break;
                    }
                    if attempt < max_attempts {
                        std::thread::sleep(Duration::from_millis(500 * attempt as u64));
                    }
                }
            }
        }
        Err(format!("HTTP {method} {url_str} failed: {last_err}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn request_once(
        &mut self,
        origin: &(String, u16),
        host_header: &str,
        host: &str,
        port: u16,
        method: &str,
        req_path: &str,
        body: Option<&str>,
        timeout_ms: u64,
    ) -> Result<HttpWire, (bool, String)> {
        let addrs: Vec<_> = (host, port)
            .to_socket_addrs()
            .map_err(|e| (false, format!("resolve {host}:{port}: {e}")))?
            .collect();
        if addrs.is_empty() {
            return Err((false, format!("no address for {host}:{port}")));
        }

        let timeout = Duration::from_millis(timeout_ms);
        let deadline = Instant::now() + timeout;
        let per_addr_timeout = (timeout / (addrs.len().min(3) as u32)).max(Duration::from_secs(2));
        let mut stream_opt = None;
        let mut last_conn_err = String::new();
        for addr in addrs {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                break;
            }
            match TcpStream::connect_timeout(&addr, rem.min(per_addr_timeout)) {
                Ok(s) => {
                    stream_opt = Some(s);
                    break;
                }
                Err(e) => {
                    last_conn_err = format!("connect {addr}: {e}");
                }
            }
        }
        let mut stream = stream_opt.ok_or_else(|| {
            if last_conn_err.is_empty() {
                (false, format!("connect {host}:{port}: timed out"))
            } else {
                (false, last_conn_err)
            }
        })?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let mut head = format!(
            "{method} {req_path} HTTP/1.0\r\nHost: {host_header}\r\nUser-Agent: Mozilla/5.0 (compatible; NC2000Bot/2.0)\r\nAccept: text/html,application/xhtml+xml,*/*\r\nConnection: close\r\n"
        );
        let cookie_str = self.cookie_header(origin);
        if !cookie_str.is_empty() {
            head.push_str(&format!("Cookie: {cookie_str}\r\n"));
        }
        if let Some(b) = body {
            head.push_str("Content-Type: application/x-www-form-urlencoded\r\n");
            head.push_str(&format!("Content-Length: {}\r\n", b.len()));
        }
        head.push_str("\r\n");

        stream
            .write_all(head.as_bytes())
            .map_err(|e| (false, format!("write headers: {e}")))?;
        if let Some(b) = body {
            stream
                .write_all(b.as_bytes())
                .map_err(|e| (false, format!("write body: {e}")))?;
        }
        let _ = stream.flush();

        let raw = read_http_response_bounded(&mut stream, deadline).map_err(|e| (false, e))?;
        let wire = decode_http(&raw).map_err(|e| {
            let non_retryable = matches!(
                e,
                WireError::HttpStatus(code)
                    if (400..500).contains(&code) && code != 408 && code != 429
            );
            (non_retryable, e.to_string())
        })?;
        for cookie in &wire.set_cookies {
            self.ingest_set_cookie(origin, cookie);
        }
        Ok(wire)
    }
}

impl CastleTransport for PbsTcpTransport {
    fn set_cookie(&mut self, url_str: &str, name: &str, value: &str) -> Result<(), String> {
        let origin = http_origin(url_str).map_err(|e| e.to_string())?;
        self.cookies
            .entry(origin)
            .or_default()
            .insert(name.to_string(), value.to_string());
        Ok(())
    }

    fn get(&mut self, url_str: &str) -> Result<HttpWire, String> {
        self.request(url_str, "GET", None, 6, DEFAULT_TIMEOUT_MS)
    }

    fn post_raw(
        &mut self,
        url_str: &str,
        body: &str,
        max_attempts: u32,
    ) -> Result<HttpWire, String> {
        self.request(url_str, "POST", Some(body), max_attempts, DEFAULT_TIMEOUT_MS)
    }
}

fn read_http_response_bounded(stream: &mut TcpStream, deadline: Instant) -> Result<Vec<u8>, String> {
    let mut raw = Vec::with_capacity(8192);
    let mut buf = [0u8; 8192];
    let mut header_end: Option<usize> = None;
    let mut expected_total: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err("read response: deadline exceeded".to_string());
        }
        let _ = stream.set_read_timeout(Some(rem));
        let n = match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read response: {e}")),
        };
        if raw.len().saturating_add(n) > MAX_HTTP_RESPONSE_BYTES {
            return Err(format!(
                "HTTP response exceeded {} byte limit",
                MAX_HTTP_RESPONSE_BYTES
            ));
        }
        raw.extend_from_slice(&buf[..n]);
        if header_end.is_none() {
            if let Some((h_end, b_start)) = find_header_end(&raw) {
                header_end = Some(b_start);
                let head_str = String::from_utf8_lossy(&raw[..h_end]);
                let mut seen_cl: Option<usize> = None;
                let mut cl_conflict = false;
                for line in head_str.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        let kl = k.trim().to_ascii_lowercase();
                        let val = v.trim();
                        if kl == "content-length" {
                            if let Ok(cl) = val.parse::<usize>() {
                                if let Some(prev) = seen_cl {
                                    if prev != cl {
                                        cl_conflict = true;
                                    }
                                } else {
                                    seen_cl = Some(cl);
                                }
                            } else {
                                cl_conflict = true;
                            }
                        } else if kl == "transfer-encoding"
                            && val.to_ascii_lowercase().contains("chunked")
                        {
                            is_chunked = true;
                        }
                    }
                }
                if !is_chunked && !cl_conflict {
                    expected_total = seen_cl.and_then(|cl| b_start.checked_add(cl));
                }
            }
        }
        if let Some(total) = expected_total {
            if raw.len() >= total {
                break;
            }
        } else if is_chunked {
            if let Some(b_start) = header_end {
                let body = &raw[b_start..];
                if (body.starts_with(b"0\r\n")
                    || body.starts_with(b"0\n")
                    || find_subslice(body, b"\n0\r\n").is_some()
                    || find_subslice(body, b"\n0\n").is_some())
                    && !matches!(decode_http(&raw), Err(WireError::TruncatedChunkedBody))
                {
                    break;
                }
            }
        }
    }
    Ok(raw)
}

fn find_header_end(raw: &[u8]) -> Option<(usize, usize)> {
    match (find_subslice(raw, b"\r\n\r\n"), find_subslice(raw, b"\n\n")) {
        (Some(c), Some(l)) if c <= l => Some((c, c + 4)),
        (Some(_), Some(l)) => Some((l, l + 2)),
        (Some(c), None) => Some((c, c + 4)),
        (None, Some(l)) => Some((l, l + 2)),
        (None, None) => None,
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Validate and canonicalize a team for Castle play and encode its `PD0` cookie ONCE
/// so both `PDINPUT.cgi` and `ProtocolAgent` see bit-identical legal sets.
pub fn prepare_castle_team(
    sets: &[PokemonSet],
    dex: &Dex,
    learnsets: &Learnsets,
    ruleset: Ruleset,
) -> Result<(Vec<PokemonSet>, String), String> {
    let canon = canonicalize_sets(sets, dex, learnsets, ruleset)?;
    let specs: Vec<TeamSlotSpec> = canon.iter().map(pokemon_set_to_slot_spec).collect();
    let pd0 = encode_pd0_cookie(&specs, Vocab::shared()).map_err(|e| e.to_string())?;
    Ok((canon, pd0))
}

fn pokemon_set_to_slot_spec(set: &PokemonSet) -> TeamSlotSpec {
    TeamSlotSpec {
        name: set.name.clone(),
        species: set.species.clone(),
        level: set.level,
        item: set.item.clone(),
        moves: set.moves.clone(),
        ivs: set
            .ivs
            .as_ref()
            .map(|m| m.iter().map(|(k, &v)| (k.clone(), v)).collect()),
        evs: set
            .evs
            .as_ref()
            .map(|m| m.iter().map(|(k, &v)| (k.clone(), v)).collect()),
    }
}
