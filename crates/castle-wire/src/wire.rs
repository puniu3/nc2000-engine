//! Pure HTTP/1.0 wire framing, EUC-JP encoding, room URL origin validation, and `PD0` cookie codec.

use std::collections::BTreeMap;
use std::fmt;

use encoding_rs::EUC_JP;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::vocab::{fold_fullwidth_ascii, pdinput_item_code, toid, Vocab};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomUrl {
    url: String,
    room_tag: String,
    host: String,
    port: u16,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum WireError {
    EmptyResponse,
    MissingHeaderTerminator,
    MalformedStatusLine(String),
    MalformedContentLength(String),
    ConflictingContentLength { first: usize, second: usize },
    TruncatedChunkedBody,
    TruncatedBody { got: usize, expected: usize },
    HttpStatus(u16),
    EmptyOkBody,
    InvalidUrl(String),
    UnsupportedScheme(String),
    InvalidRoomSpec(String),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyResponse => write!(f, "empty HTTP response"),
            Self::MissingHeaderTerminator => write!(f, "malformed HTTP response: missing header terminator"),
            Self::MalformedStatusLine(s) => write!(f, "malformed HTTP status line: `{s}`"),
            Self::MalformedContentLength(v) => write!(f, "malformed Content-Length header: `{v}`"),
            Self::ConflictingContentLength { first, second } => {
                write!(f, "conflicting Content-Length headers: {first} vs {second}")
            }
            Self::TruncatedChunkedBody => write!(f, "truncated or malformed chunked HTTP body"),
            Self::TruncatedBody { got, expected } => {
                write!(f, "truncated HTTP body ({got}/{expected} bytes)")
            }
            Self::HttpStatus(code) => write!(f, "HTTP {code}"),
            Self::EmptyOkBody => write!(f, "empty HTTP 200 body"),
            Self::InvalidUrl(msg) => write!(f, "invalid URL: {msg}"),
            Self::UnsupportedScheme(sch) => {
                write!(f, "unsupported URL scheme `{sch}` (Castle HTTP supports http:// only)")
            }
            Self::InvalidRoomSpec(spec) => write!(f, "invalid Castle room specifier `{spec}`"),
        }
    }
}

impl std::error::Error for WireError {}

impl RoomUrl {
    /// Parse a room letter (`C..O`, fullwidth allowed), Castle alias (`第1..第6`), or `http://` URL.
    /// Rejects non-HTTP schemes (`https://`, etc.) and invalid specifiers.
    pub fn parse(raw: &str) -> Result<Self, WireError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(WireError::InvalidRoomSpec(raw.to_string()));
        }
        if trimmed.contains("://") {
            let mut parsed =
                Url::parse(trimmed).map_err(|e| WireError::InvalidUrl(format!("{trimmed}: {e}")))?;
            if parsed.scheme() != "http" {
                return Err(WireError::UnsupportedScheme(parsed.scheme().to_string()));
            }
            let host = parsed
                .host_str()
                .ok_or_else(|| WireError::InvalidUrl(format!("missing host in `{trimmed}`")))?
                .to_ascii_lowercase();
            let port = parsed.port_or_known_default().unwrap_or(80);
            parsed.set_query(None);
            parsed.set_fragment(None);
            let url = parsed.to_string();
            let room_tag = url
                .split("/PBS/_/")
                .nth(1)
                .and_then(|s| s.split('/').next())
                .filter(|s| !s.is_empty())
                .unwrap_or("ROOM")
                .to_ascii_uppercase();
            return Ok(Self {
                url,
                room_tag,
                host,
                port,
            });
        }

        let mapped = match trimmed {
            "第1" | "第一" | "第１" => "C",
            "第2" | "第二" | "第２" => "D",
            "第3" | "第三" | "第３" => "E",
            "第4" | "第四" | "第４" => "F",
            "第5" | "第五" | "第５" => "G",
            "第6" | "第六" | "第６" => "H",
            other => other,
        };
        let folded = fold_fullwidth_ascii(mapped).trim().to_ascii_uppercase();
        if folded.len() == 1 && folded.bytes().all(|b| b.is_ascii_alphabetic()) {
            let url = format!("http://psense.lib.net/PBS/_/{folded}/PS.cgi");
            return Ok(Self {
                url,
                room_tag: folded,
                host: "psense.lib.net".to_string(),
                port: 80,
            });
        }
        Err(WireError::InvalidRoomSpec(raw.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.url
    }

    pub fn room_tag(&self) -> &str {
        &self.room_tag
    }

    pub fn origin(&self) -> (&str, u16) {
        (&self.host, self.port)
    }

    pub fn same_origin_url(&self, other: &str) -> bool {
        http_origin(other).is_ok_and(|(h, p)| h == self.host && p == self.port)
    }

    pub fn with_action(&self, action: &str) -> Result<String, WireError> {
        url_with_action(&self.url, action)
    }

    pub fn resolve_relative(&self, location: &str) -> Result<String, WireError> {
        resolve_url_relative(&self.url, location)
    }
}

pub fn http_origin(url_str: &str) -> Result<(String, u16), WireError> {
    let parsed =
        Url::parse(url_str).map_err(|e| WireError::InvalidUrl(format!("{url_str}: {e}")))?;
    if parsed.scheme() != "http" {
        return Err(WireError::UnsupportedScheme(parsed.scheme().to_string()));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| WireError::InvalidUrl(format!("missing host in `{url_str}`")))?
        .to_ascii_lowercase();
    let port = parsed.port_or_known_default().unwrap_or(80);
    Ok((host, port))
}

pub fn same_origin(a: &str, b: &str) -> bool {
    match (http_origin(a), http_origin(b)) {
        (Ok(oa), Ok(ob)) => oa == ob,
        _ => false,
    }
}

pub fn url_with_action(base_url: &str, action: &str) -> Result<String, WireError> {
    let mut parsed =
        Url::parse(base_url).map_err(|e| WireError::InvalidUrl(format!("{base_url}: {e}")))?;
    if parsed.scheme() != "http" {
        return Err(WireError::UnsupportedScheme(parsed.scheme().to_string()));
    }
    parsed.set_fragment(None);
    parsed
        .query_pairs_mut()
        .clear()
        .append_pair("ACTION", action);
    Ok(parsed.to_string())
}

pub fn resolve_url_relative(base_url: &str, location: &str) -> Result<String, WireError> {
    let base =
        Url::parse(base_url).map_err(|e| WireError::InvalidUrl(format!("{base_url}: {e}")))?;
    let joined = base
        .join(location.trim())
        .map_err(|e| WireError::InvalidUrl(format!("join `{location}` onto `{base_url}`: {e}")))?;
    Ok(joined.to_string())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpWire {
    pub status_code: u16,
    pub location: String,
    pub set_cookies: Vec<String>,
    pub html: String,
    pub had_encoding_errors: bool,
}

impl HttpWire {
    pub fn ok_html(html: impl Into<String>) -> Self {
        Self {
            status_code: 200,
            location: String::new(),
            set_cookies: Vec::new(),
            html: html.into(),
            had_encoding_errors: false,
        }
    }

    pub fn redirect(status_code: u16, location: impl Into<String>) -> Self {
        Self {
            status_code,
            location: location.into(),
            set_cookies: Vec::new(),
            html: String::new(),
            had_encoding_errors: false,
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_chunked_body(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let nl = find_subslice(&raw[pos..], b"\n")?;
        let line_end = pos + nl;
        let line = std::str::from_utf8(&raw[pos..line_end])
            .ok()?
            .trim_end_matches('\r');
        let size_hex = line.split(';').next()?.trim();
        if size_hex.is_empty() {
            return None;
        }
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

/// Strictly decode raw HTTP/1.0 response bytes into `HttpWire`.
pub fn decode_http(raw: &[u8]) -> Result<HttpWire, WireError> {
    if raw.is_empty() {
        return Err(WireError::EmptyResponse);
    }
    let (head_bytes, mut body_bytes) = match (
        find_subslice(raw, b"\r\n\r\n"),
        find_subslice(raw, b"\n\n"),
    ) {
        (Some(c), Some(l)) if c <= l => (&raw[..c], &raw[c + 4..]),
        (Some(_), Some(l)) => (&raw[..l], &raw[l + 2..]),
        (Some(c), None) => (&raw[..c], &raw[c + 4..]),
        (None, Some(l)) => (&raw[..l], &raw[l + 2..]),
        (None, None) => return Err(WireError::MissingHeaderTerminator),
    };

    let head_str = String::from_utf8_lossy(head_bytes);
    let mut lines = head_str.lines();
    let status_line = lines.next().unwrap_or("");
    let mut status_parts = status_line.split_whitespace();
    let http_ver = status_parts.next().unwrap_or("");
    if !http_ver.starts_with("HTTP/") {
        return Err(WireError::MalformedStatusLine(status_line.to_string()));
    }
    let status_code = status_parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| WireError::MalformedStatusLine(status_line.to_string()))?;

    let mut location = String::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut set_cookies = Vec::new();

    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "set-cookie" {
                set_cookies.push(val.to_string());
            } else if kl == "location" {
                location = val.to_string();
            } else if kl == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            } else if kl == "content-length" {
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| WireError::MalformedContentLength(val.to_string()))?;
                if let Some(prev) = content_length {
                    if prev != parsed {
                        return Err(WireError::ConflictingContentLength {
                            first: prev,
                            second: parsed,
                        });
                    }
                }
                content_length = Some(parsed);
            }
        }
    }

    let decoded_chunked;
    if is_chunked {
        decoded_chunked =
            decode_chunked_body(body_bytes).ok_or(WireError::TruncatedChunkedBody)?;
        body_bytes = &decoded_chunked;
    } else if let Some(expected) = content_length {
        if body_bytes.len() < expected {
            return Err(WireError::TruncatedBody {
                got: body_bytes.len(),
                expected,
            });
        }
        body_bytes = &body_bytes[..expected];
    }

    if status_code >= 400 {
        return Err(WireError::HttpStatus(status_code));
    }
    if status_code == 200 && body_bytes.is_empty() {
        return Err(WireError::EmptyOkBody);
    }

    let (decoded, _, had_errors) = EUC_JP.decode(body_bytes);
    Ok(HttpWire {
        status_code,
        location,
        set_cookies,
        html: decoded.into_owned(),
        had_encoding_errors: had_errors,
    })
}

/// Decode raw EUC-JP bytes to UTF-8, returning `(text, had_encoding_errors)`.
pub fn decode_euc_jp(bytes: &[u8]) -> (String, bool) {
    let (decoded, _, bad) = EUC_JP.decode(bytes);
    (decoded.into_owned(), bad)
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

pub fn encode_form_pairs_euc_jp(fields: &[(String, String)]) -> String {
    fields
        .iter()
        .map(|(k, v)| format!("{}={}", encode_euc_jp_percent(k), encode_euc_jp_percent(v)))
        .collect::<Vec<_>>()
        .join("&")
}

/// Extract and EUC-JP percent-decode a query parameter from a parsed URL.
pub fn decode_query_param_euc_jp(url: &Url, target_key: &str) -> Option<String> {
    let query = url.query()?;
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if k == target_key {
            let bytes = v.as_bytes();
            let mut raw = Vec::with_capacity(bytes.len());
            let mut i = 0;
            while i < bytes.len() {
                if bytes[i] == b'+' {
                    raw.push(b' ');
                    i += 1;
                } else if bytes[i] == b'%' && i + 2 < bytes.len() {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                        if let Ok(b) = u8::from_str_radix(hex, 16) {
                            raw.push(b);
                            i += 3;
                            continue;
                        }
                    }
                    raw.push(bytes[i]);
                    i += 1;
                } else {
                    raw.push(bytes[i]);
                    i += 1;
                }
            }
            let (decoded, _, _) = EUC_JP.decode(&raw);
            return Some(decoded.into_owned());
        }
    }
    None
}

/// Pure, engine-independent Pokémon set descriptor for `PD0` Cookie encoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamSlotSpec {
    #[serde(default)]
    pub name: String,
    pub species: String,
    #[serde(default = "default_level")]
    pub level: u8,
    #[serde(default)]
    pub item: String,
    #[serde(default)]
    pub moves: Vec<String>,
    #[serde(default)]
    pub ivs: Option<BTreeMap<String, u8>>,
    #[serde(default)]
    pub evs: Option<BTreeMap<String, u16>>,
}

fn default_level() -> u8 {
    50
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum CodecError {
    InvalidTeamLength { got: usize, expected: &'static str },
    InvalidLevel { slot: usize, level: u8 },
    UnknownSpecies { slot: usize, species: String },
    TooManyMoves { slot: usize, count: usize },
    UnknownMove { slot: usize, move_name: String },
    DuplicateMove { slot: usize, code: u16, move_name: String },
    UnsupportedItem { slot: usize, item: String },
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTeamLength { got, expected } => {
                write!(f, "invalid PD0 team length {got} (expected {expected})")
            }
            Self::InvalidLevel { slot, level } => {
                write!(f, "invalid level {level} at slot {slot}")
            }
            Self::UnknownSpecies { slot, species } => {
                write!(f, "unknown species `{species}` at slot {slot}")
            }
            Self::TooManyMoves { slot, count } => {
                write!(f, "too many moves ({count} > 4) at slot {slot}")
            }
            Self::UnknownMove { slot, move_name } => {
                write!(f, "unknown move `{move_name}` at slot {slot}")
            }
            Self::DuplicateMove {
                slot,
                code,
                move_name,
            } => write!(
                f,
                "duplicate move code {code} (`{move_name}`) at slot {slot}"
            ),
            Self::UnsupportedItem { slot, item } => {
                write!(f, "unsupported PDINPUT item `{item}` at slot {slot}")
            }
        }
    }
}

impl std::error::Error for CodecError {}

/// Encode a standard 6-Pokémon team into the `PD0` Cookie value (`1_x_<r1>_x_..._x_<r6>`).
pub fn encode_pd0_cookie(team: &[TeamSlotSpec], vocab: &Vocab) -> Result<String, CodecError> {
    if team.len() != 6 {
        return Err(CodecError::InvalidTeamLength {
            got: team.len(),
            expected: "6",
        });
    }
    encode_pd0_records(team, vocab)
}

/// Encode `1..=6` Pokémon slots into the `PD0` Cookie wire format.
pub fn encode_pd0_records(team: &[TeamSlotSpec], vocab: &Vocab) -> Result<String, CodecError> {
    if team.is_empty() || team.len() > 6 {
        return Err(CodecError::InvalidTeamLength {
            got: team.len(),
            expected: "1..=6",
        });
    }
    let mut records = Vec::with_capacity(team.len());
    for (slot, s) in team.iter().enumerate() {
        if s.level == 0 || s.level > 100 {
            return Err(CodecError::InvalidLevel {
                slot,
                level: s.level,
            });
        }
        let sp_raw = if s.species.is_empty() {
            &s.name
        } else {
            &s.species
        };
        let sp_id = toid(sp_raw);
        let sp = vocab.species_meta(&sp_id).ok_or_else(|| {
            CodecError::UnknownSpecies {
                slot,
                species: sp_raw.to_string(),
            }
        })?;
        if sp.num == 0 || sp.base_hp <= 0 {
            return Err(CodecError::UnknownSpecies {
                slot,
                species: sp_raw.to_string(),
            });
        }
        if s.moves.len() > 4 {
            return Err(CodecError::TooManyMoves {
                slot,
                count: s.moves.len(),
            });
        }

        let level = s.level as u32;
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

        let mut move_codes = [0u16; 4];
        let mut move_pps = [0u32; 4];
        let mut pp_ups = [0u32; 4];
        for (i, raw_mv) in s.moves.iter().enumerate() {
            let mut m_id = toid(raw_mv);
            if m_id.starts_with("hiddenpower") {
                m_id = "hiddenpower".to_string();
            }
            let mv = vocab.move_meta(&m_id).ok_or_else(|| {
                CodecError::UnknownMove {
                    slot,
                    move_name: raw_mv.clone(),
                }
            })?;
            if mv.num == 0 {
                return Err(CodecError::UnknownMove {
                    slot,
                    move_name: raw_mv.clone(),
                });
            }
            let code = mv.num + 1;
            if move_codes[..i].contains(&code) {
                return Err(CodecError::DuplicateMove {
                    slot,
                    code,
                    move_name: raw_mv.clone(),
                });
            }
            let pp_up = if mv.no_pp_boosts { 0 } else { 3 };
            move_codes[i] = code;
            move_pps[i] = mv.pp + (mv.pp / 5) * pp_up;
            pp_ups[i] = pp_up;
        }

        let base_hp = sp.base_hp as u32;
        let max_hp = (((base_hp + hp_dv) * 2 + do_hp) * level) / 100 + level + 10;
        let item_id = toid(&s.item);
        let item_code = pdinput_item_code(&item_id).ok_or_else(|| {
            CodecError::UnsupportedItem {
                slot,
                item: s.item.clone(),
            }
        })?;

        let fields = [
            sp.num.to_string(),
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
