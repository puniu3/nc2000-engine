//! Strict HTTP/1.0 TCP client for Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`),
//! EUC-JP form encoding, and canonical `PD0` 26-field cookie encoding.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

const MAX_HTTP_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

use encoding_rs::EUC_JP;
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex};
use nc2000_engine::rules::Ruleset;
use nc2000_engine::validate::Learnsets;
use url::Url;

use crate::assets::raw_dex_json;
use crate::teams::canonicalize_sets;

#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status_code: u16,
    pub location: String,
    pub html: String,
}

#[derive(Clone, Debug, Default)]
pub struct PbsHttpClient {
    /// Origin-scoped cookie jar keyed by `(lowercase_host, port)`.
    cookies: BTreeMap<(String, u16), BTreeMap<String, String>>,
}

/// Parse an HTTP-only URL and extract `(lowercase_host, port)` origin key.
/// Rejects `https://` and any other non-HTTP scheme before any socket I/O or cookie use.
pub fn http_origin(url_str: &str) -> Result<(String, u16), String> {
    let parsed = Url::parse(url_str).map_err(|e| format!("bad url `{url_str}`: {e}"))?;
    if parsed.scheme() != "http" {
        return Err(format!(
            "unsupported URL scheme `{}` in `{url_str}` (Castle HTTP client supports http:// only)",
            parsed.scheme()
        ));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| format!("missing host in `{url_str}`"))?
        .to_ascii_lowercase();
    let port = parsed.port_or_known_default().unwrap_or(80);
    Ok((host, port))
}

/// True iff both URLs are valid `http://` URLs with identical `(host, port)`.
pub fn same_origin(a: &str, b: &str) -> bool {
    match (http_origin(a), http_origin(b)) {
        (Ok(oa), Ok(ob)) => oa == ob,
        _ => false,
    }
}

impl PbsHttpClient {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_cookie_for_url(
        &mut self,
        url_str: &str,
        name: &str,
        value: &str,
    ) -> Result<(), String> {
        let origin = http_origin(url_str)?;
        self.cookies
            .entry(origin)
            .or_default()
            .insert(name.to_string(), value.to_string());
        Ok(())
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

    pub fn get(&mut self, url_str: &str) -> Result<HttpResponse, String> {
        self.request(url_str, "GET", None, 6, 10_000)
    }

    pub fn post_raw(
        &mut self,
        url_str: &str,
        body: &str,
        max_attempts: u32,
    ) -> Result<HttpResponse, String> {
        self.request(url_str, "POST", Some(body), max_attempts, 10_000)
    }

    pub fn post_form(
        &mut self,
        url_str: &str,
        fields: &[(&str, &str)],
        max_attempts: u32,
    ) -> Result<HttpResponse, String> {
        let body = encode_form_euc_jp(fields);
        self.post_raw(url_str, &body, max_attempts)
    }

    fn request(
        &mut self,
        url_str: &str,
        method: &str,
        body: Option<&str>,
        max_attempts: u32,
        timeout_ms: u64,
    ) -> Result<HttpResponse, String> {
        let parsed = Url::parse(url_str).map_err(|e| format!("bad url `{url_str}`: {e}"))?;
        if parsed.scheme() != "http" {
            return Err(format!(
                "unsupported URL scheme `{}` in `{url_str}` (Castle HTTP client supports http:// only)",
                parsed.scheme()
            ));
        }
        let host = parsed
            .host_str()
            .ok_or_else(|| format!("missing host in `{url_str}`"))?;
        let port = parsed.port_or_known_default().unwrap_or(80);
        let origin = (host.to_ascii_lowercase(), port);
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
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    let non_retryable_4xx = e
                        .strip_prefix("HTTP ")
                        .and_then(|rest| rest.split_whitespace().next())
                        .and_then(|s| s.parse::<u16>().ok())
                        .is_some_and(|code| (400..500).contains(&code) && code != 408 && code != 429);
                    last_err = e;
                    if non_retryable_4xx {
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
    ) -> Result<HttpResponse, String> {
        let addrs: Vec<_> = (host, port)
            .to_socket_addrs()
            .map_err(|e| format!("resolve {host}:{port}: {e}"))?
            .collect();
        if addrs.is_empty() {
            return Err(format!("no address for {host}:{port}"));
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
                format!("connect {host}:{port}: timed out")
            } else {
                last_conn_err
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
            .map_err(|e| format!("write headers: {e}"))?;
        if let Some(b) = body {
            stream
                .write_all(b.as_bytes())
                .map_err(|e| format!("write body: {e}"))?;
        }
        let _ = stream.flush();

        let raw = read_http_response_bounded(&mut stream, deadline)?;
        parse_http_response(&raw, |cookie| self.ingest_set_cookie(origin, cookie))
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
                for line in head_str.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        let kl = k.trim().to_ascii_lowercase();
                        let val = v.trim();
                        if kl == "content-length" {
                            if let Ok(cl) = val.parse::<usize>() {
                                expected_total = b_start.checked_add(cl);
                            }
                        } else if kl == "transfer-encoding"
                            && val.to_ascii_lowercase().contains("chunked")
                        {
                            is_chunked = true;
                        }
                    }
                }
            }
        }
        if let Some(total) = expected_total {
            if raw.len() >= total {
                break;
            }
        } else if is_chunked {
            if let Some(b_start) = header_end {
                if decode_chunked_body(&raw[b_start..]).is_some() {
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

fn decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let nl = find_subslice(&raw[pos..], b"\n")?;
        let line_end = pos + nl;
        let line = std::str::from_utf8(&raw[pos..line_end]).ok()?.trim_end_matches('\r');
        let size_hex = line.split(';').next()?.trim();
        let size = usize::from_str_radix(size_hex, 16).ok()?;
        pos = line_end + 1;
        if size == 0 {
            return Some(out);
        }
        let end = pos.checked_add(size)?;
        if end > raw.len() {
            return None;
        }
        out.extend_from_slice(&raw[pos..end]);
        pos = end;
        if raw.get(pos) == Some(&b'\r') {
            pos += 1;
        }
        if raw.get(pos) != Some(&b'\n') {
            return None;
        }
        pos += 1;
    }
}

/// Strictly parse raw HTTP/1.0 response bytes into `HttpResponse`.
/// Rejects empty responses, missing header terminators, invalid status lines,
/// truncated bodies (`< Content-Length`), and empty `200 OK` bodies.
pub fn parse_http_response(
    raw: &[u8],
    mut on_set_cookie: impl FnMut(&str),
) -> Result<HttpResponse, String> {
    if raw.is_empty() {
        return Err("empty HTTP response".to_string());
    }
    let (head_bytes, mut body_bytes) = match (
        find_subslice(raw, b"\r\n\r\n"),
        find_subslice(raw, b"\n\n"),
    ) {
        (Some(c), Some(l)) if c <= l => (&raw[..c], &raw[c + 4..]),
        (Some(_), Some(l)) => (&raw[..l], &raw[l + 2..]),
        (Some(c), None) => (&raw[..c], &raw[c + 4..]),
        (None, Some(l)) => (&raw[..l], &raw[l + 2..]),
        (None, None) => {
            return Err(format!(
                "malformed HTTP response: missing header terminator ({} bytes)",
                raw.len()
            ));
        }
    };

    let head_str = String::from_utf8_lossy(head_bytes);
    let mut lines = head_str.lines();
    let status_line = lines.next().unwrap_or("");
    let mut status_parts = status_line.split_whitespace();
    let http_ver = status_parts.next().unwrap_or("");
    if !http_ver.starts_with("HTTP/") {
        return Err(format!("malformed HTTP status line: `{status_line}`"));
    }
    let status_code = status_parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line: `{status_line}`"))?;

    let mut location = String::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut pending_cookies: Vec<&str> = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "set-cookie" {
                pending_cookies.push(val);
            } else if kl == "location" {
                location = val.to_string();
            } else if kl == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            } else if kl == "content-length" {
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| format!("malformed Content-Length header: `{val}`"))?;
                if let Some(prev) = content_length {
                    if prev != parsed {
                        return Err(format!(
                            "conflicting Content-Length headers: {prev} vs {parsed}"
                        ));
                    }
                }
                content_length = Some(parsed);
            }
        }
    }
    let decoded_chunked;
    if is_chunked {
        decoded_chunked = decode_chunked_body(body_bytes)
            .ok_or_else(|| "truncated or malformed chunked HTTP body".to_string())?;
        body_bytes = &decoded_chunked;
    } else if let Some(expected) = content_length {
        if body_bytes.len() < expected {
            return Err(format!(
                "truncated HTTP response ({}/{} bytes)",
                body_bytes.len(),
                expected
            ));
        }
        body_bytes = &body_bytes[..expected];
    }
    if status_code >= 400 {
        return Err(format!("HTTP {status_code}"));
    }
    if status_code == 200 && body_bytes.is_empty() {
        return Err("empty HTTP 200 body".to_string());
    }
    for cookie in pending_cookies {
        on_set_cookie(cookie);
    }

    let (decoded, _, _) = EUC_JP.decode(body_bytes);
    Ok(HttpResponse {
        status_code,
        location,
        html: decoded.into_owned(),
    })
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Percent-encode a string in EUC-JP for `application/x-www-form-urlencoded`.
pub fn encode_euc_jp_percent(s: &str) -> String {
    let (bytes, _, _) = EUC_JP.encode(s);
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes.as_ref() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'*') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

pub fn encode_form_euc_jp(fields: &[(&str, &str)]) -> String {
    fields
        .iter()
        .map(|(k, v)| format!("{}={}", encode_euc_jp_percent(k), encode_euc_jp_percent(v)))
        .collect::<Vec<_>>()
        .join("&")
}

/// Map canonical item id to `PDINPUT.cgi` numeric item code.
pub fn pdinput_item_code(item_id: &str) -> Option<u16> {
    let code = match item_id {
        "" => 0,
        "masterball" => 2,
        "ultraball" => 3,
        "brightpowder" => 4,
        "greatball" => 5,
        "pokeball" => 6,
        "moonstone" => 9,
        "firestone" => 23,
        "thunderstone" => 24,
        "waterstone" => 25,
        "luckypunch" => 31,
        "leafstone" => 35,
        "metalpowder" => 36,
        "quickclaw" => 74,
        "psncureberry" => 75,
        "softsand" => 77,
        "sharpbeak" => 78,
        "przcureberry" => 79,
        "burntberry" => 80,
        "iceberry" => 81,
        "poisonbarb" => 82,
        "kingsrock" => 83,
        "bitterberry" => 84,
        "mintberry" => 85,
        "silverpowder" => 89,
        "mysticwater" => 96,
        "twistedspoon" => 97,
        "blackbelt" => 99,
        "blackglasses" => 103,
        "pinkbow" => 105,
        "stick" => 106,
        "nevermeltice" => 108,
        "magnet" => 109,
        "miracleberry" => 110,
        "spelltag" => 114,
        "miracleseed" => 118,
        "thickclub" => 119,
        "focusband" => 120,
        "hardstone" => 126,
        "charcoal" => 139,
        "berryjuice" => 140,
        "scopelens" => 141,
        "metalcoat" => 144,
        "dragonfang" => 145,
        "leftovers" => 147,
        "mysteryberry" => 151,
        "dragonscale" => 152,
        "berserkgene" => 153,
        "heavyball" => 158,
        "mail" | "flowermail" => 159,
        "levelball" => 160,
        "lureball" => 161,
        "fastball" => 162,
        "lightball" => 164,
        "friendball" => 165,
        "moonball" => 166,
        "loveball" => 167,
        "sunstone" => 170,
        "polkadotbow" => 171,
        "upgrade" => 173,
        "berry" => 174,
        "goldberry" => 175,
        "sportball" | "parkball" => 178,
        "surfmail" => 182,
        "litebluemail" => 183,
        "portraitmail" => 184,
        "lovelymail" => 185,
        "eonmail" => 186,
        "morphmail" => 187,
        "blueskymail" => 188,
        "musicmail" => 189,
        "miragemail" => 190,
        _ => return None,
    };
    Some(code)
}

/// Validate and canonicalize a team for Castle play and encode its `PD0` cookie ONCE
/// so both `PDINPUT.cgi` and `ProtocolAgent` see bit-identical legal sets.
/// Never silently rewrites inert items (`bitterberry` stays code 84).
pub fn prepare_castle_team(
    sets: &[PokemonSet],
    dex: &Dex,
    learnsets: &Learnsets,
    ruleset: Ruleset,
) -> Result<(Vec<PokemonSet>, String), String> {
    let canon = canonicalize_sets(sets, dex, learnsets, ruleset)?;
    let pd0 = encode_team_pd0_cookie(&canon, dex)?;
    Ok((canon, pd0))
}

/// Encode a canonicalized 6-Pokemon team into the `PD0` Cookie value (`1_x_<rec1>_x_...`).
pub fn encode_team_pd0_cookie(sets: &[PokemonSet], dex: &Dex) -> Result<String, String> {
    let raw_dex = raw_dex_json();
    let mut records = Vec::with_capacity(sets.len());
    for s in sets {
        let sp_id = toid(if s.species.is_empty() {
            &s.name
        } else {
            &s.species
        });
        let sp_json = raw_dex
            .get("species")
            .and_then(|m| m.get(&sp_id))
            .ok_or_else(|| format!("unknown species for PDINPUT: `{sp_id}`"))?;
        let sp_num = sp_json
            .get("num")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing species num for `{sp_id}`"))?;
        let base_hp = sp_json
            .get("baseStats")
            .and_then(|b| b.get("hp"))
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("missing baseStats.hp for `{sp_id}`"))? as u32;

        let level = s.level.max(1) as u32;
        let iv_val = |k: &str, fallback: Option<&str>| -> u32 {
            s.ivs
                .as_ref()
                .and_then(|m| {
                    m.get(k)
                        .copied()
                        .or_else(|| fallback.and_then(|fk| m.get(fk).copied()))
                })
                .unwrap_or(31) as u32
        };
        let atk_dv = (iv_val("atk", None) / 2).min(15);
        let def_dv = (iv_val("def", None) / 2).min(15);
        let spe_dv = (iv_val("spe", None) / 2).min(15);
        let spc_dv = (iv_val("spa", Some("spd")) / 2).min(15);
        let hp_dv =
            ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1);

        let ev_val = |k: &str, fallback: Option<&str>| -> u32 {
            s.evs
                .as_ref()
                .and_then(|m| {
                    m.get(k)
                        .copied()
                        .or_else(|| fallback.and_then(|fk| m.get(fk).copied()))
                })
                .unwrap_or(255) as u32
        };
        let do_hp = (ev_val("hp", None) / 4).min(63);
        let do_atk = (ev_val("atk", None) / 4).min(63);
        let do_def = (ev_val("def", None) / 4).min(63);
        let do_spe = (ev_val("spe", None) / 4).min(63);
        let do_spc = (ev_val("spa", Some("spd")) / 4).min(63);

        let mut move_codes = [0u64; 4];
        let mut move_pps = [0u32; 4];
        let mut pp_ups = [0u32; 4];
        for i in 0..4 {
            if let Some(raw_mv) = s.moves.get(i) {
                let mut m_id = toid(raw_mv);
                if m_id.starts_with("hiddenpower") {
                    m_id = "hiddenpower".to_string();
                }
                let mv_json = raw_dex
                    .get("moves")
                    .and_then(|m| m.get(&m_id))
                    .ok_or_else(|| format!("unknown move for PDINPUT: `{raw_mv}`"))?;
                let mv_num = mv_json
                    .get("num")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("missing move num for `{m_id}`"))?;
                let base_pp = dex
                    .moves
                    .id(&m_id)
                    .map(|mid| dex.move_static(mid).pp as u32)
                    .unwrap_or_else(|| {
                        mv_json.get("pp").and_then(|v| v.as_u64()).unwrap_or(5) as u32
                    });
                let no_pp_boosts = mv_json
                    .get("noPPBoosts")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    || matches!(m_id.as_str(), "sketch" | "struggle");
                let pp_up = if no_pp_boosts { 0u32 } else { 3u32 };
                let code = mv_num + 1;
                if move_codes[..i].contains(&code) {
                    return Err(format!("duplicate move code {code} (`{raw_mv}`) in PDINPUT record"));
                }
                move_codes[i] = code;
                move_pps[i] = base_pp + (base_pp / 5) * pp_up;
                pp_ups[i] = pp_up;
            }
        }

        let max_hp = (((base_hp + hp_dv) * 2 + do_hp) * level) / 100 + level + 10;
        let item_id = toid(&s.item);
        let item_code = pdinput_item_code(&item_id)
            .ok_or_else(|| format!("unsupported PDINPUT item `{}`", s.item))?;

        let fields = [
            sp_num.to_string(),
            level.to_string(),
            format!("{atk_dv:X}"),
            format!("{def_dv:X}"),
            format!("{spe_dv:X}"),
            format!("{spc_dv:X}"),
            do_hp.to_string(),
            do_atk.to_string(),
            do_def.to_string(),
            do_spe.to_string(),
            do_spc.to_string(),
            move_codes[0].to_string(),
            move_codes[1].to_string(),
            move_codes[2].to_string(),
            move_codes[3].to_string(),
            move_pps[0].to_string(),
            move_pps[1].to_string(),
            move_pps[2].to_string(),
            move_pps[3].to_string(),
            pp_ups[0].to_string(),
            pp_ups[1].to_string(),
            pp_ups[2].to_string(),
            pp_ups[3].to_string(),
            max_hp.to_string(),
            "0".to_string(),
            item_code.to_string(),
        ];
        records.push(fields.join("_"));
    }
    Ok(format!("1_x_{}", records.join("_x_")))
}
