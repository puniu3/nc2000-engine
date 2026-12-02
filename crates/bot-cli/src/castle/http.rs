//! Raw HTTP/1.0 TCP client for `psense.lib.net` (`PS.cgi` / `PDINPUT.cgi`),
//! EUC-JP encoding/decoding, and `PD0` 26-field cookie encoding.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use encoding_rs::EUC_JP;
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex};
use url::Url;

use crate::assets::{i18n_ja, raw_dex_json};

#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status_code: u16,
    pub location: String,
    pub html: String,
}

#[derive(Clone, Debug, Default)]
pub struct PbsHttpClient {
    cookies: BTreeMap<String, String>,
}

impl PbsHttpClient {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_cookie(&mut self, name: &str, value: &str) {
        self.cookies.insert(name.to_string(), value.to_string());
    }

    fn cookie_header(&self) -> String {
        self.cookies
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("; ")
    }

    fn ingest_set_cookie(&mut self, raw: &str) {
        let first = raw.split(';').next().unwrap_or("").trim();
        if let Some((k, v)) = first.split_once('=') {
            let k = k.trim();
            if !k.is_empty() {
                self.cookies.insert(k.to_string(), v.trim().to_string());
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
        let host = parsed
            .host_str()
            .ok_or_else(|| format!("missing host in `{url_str}`"))?;
        let port = parsed.port_or_known_default().unwrap_or(80);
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
            match self.request_once(&host_header, host, port, method, &req_path, body, timeout_ms) {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    last_err = e;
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
        host_header: &str,
        host: &str,
        port: u16,
        method: &str,
        req_path: &str,
        body: Option<&str>,
        timeout_ms: u64,
    ) -> Result<HttpResponse, String> {
        let addr = (host, port)
            .to_socket_addrs()
            .map_err(|e| format!("resolve {host}:{port}: {e}"))?
            .next()
            .ok_or_else(|| format!("no address for {host}:{port}"))?;

        let timeout = Duration::from_millis(timeout_ms);
        let mut stream = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("connect {addr}: {e}"))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let mut head = format!(
            "{method} {req_path} HTTP/1.0\r\nHost: {host_header}\r\nUser-Agent: Mozilla/5.0 (compatible; NC2000Bot/2.0)\r\nAccept: text/html,application/xhtml+xml,*/*\r\nConnection: close\r\n"
        );
        let cookie_str = self.cookie_header();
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

        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .map_err(|e| format!("read response: {e}"))?;
        if raw.is_empty() {
            return Err("empty HTTP response".to_string());
        }

        let (head_bytes, body_bytes) = if let Some(idx) = find_subslice(&raw, b"\r\n\r\n") {
            (&raw[..idx], &raw[idx + 4..])
        } else if let Some(idx) = find_subslice(&raw, b"\n\n") {
            (&raw[..idx], &raw[idx + 2..])
        } else {
            (&[][..], &raw[..])
        };

        let head_str = String::from_utf8_lossy(head_bytes);
        let mut lines = head_str.lines();
        let status_line = lines.next().unwrap_or("");
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(200);

        let mut location = String::new();
        let mut content_length: Option<usize> = None;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let val = v.trim();
                if kl == "set-cookie" {
                    self.ingest_set_cookie(val);
                } else if kl == "location" {
                    location = val.to_string();
                } else if kl == "content-length" {
                    if let Ok(n) = val.parse::<usize>() {
                        content_length = Some(n);
                    }
                }
            }
        }
        if let Some(expected) = content_length {
            if body_bytes.len() < expected {
                return Err(format!(
                    "truncated HTTP response ({}/{} bytes)",
                    body_bytes.len(),
                    expected
                ));
            }
        }

        let (decoded, _, _) = EUC_JP.decode(body_bytes);
        Ok(HttpResponse {
            status_code,
            location,
            html: decoded.into_owned(),
        })
    }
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
        // PBS workaround: bitterberry (84) is broken in PS.cgi; map to iceberry (81)
        "bitterberry" => 81,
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
        _ => return None,
    };
    Some(code)
}

/// Encode a 6-Pokemon team into the `PD0` Cookie value (`1_x_<rec1>_x_...`).
pub fn encode_team_pd0_cookie(sets: &[PokemonSet], dex: &Dex) -> Result<String, String> {
    let raw_dex = raw_dex_json();
    let _ = i18n_ja();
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
        let iv_val = |k: &str| -> u32 {
            s.ivs
                .as_ref()
                .and_then(|m| m.get(k))
                .copied()
                .unwrap_or(31) as u32
        };
        let atk_dv = (iv_val("atk") / 2).min(15);
        let def_dv = (iv_val("def") / 2).min(15);
        let spe_dv = (iv_val("spe") / 2).min(15);
        let spc_dv = (iv_val("spa") / 2).min(15);
        let hp_dv =
            ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1);

        let ev_val = |k: &str| -> u32 {
            s.evs
                .as_ref()
                .and_then(|m| m.get(k))
                .copied()
                .unwrap_or(255) as u32
        };
        let do_hp = (ev_val("hp") / 4).min(63);
        let do_atk = (ev_val("atk") / 4).min(63);
        let do_def = (ev_val("def") / 4).min(63);
        let do_spe = (ev_val("spe") / 4).min(63);
        let do_spc = (ev_val("spa") / 4).min(63);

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
                let pp_up = 3u32;
                move_codes[i] = mv_num + 1;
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
