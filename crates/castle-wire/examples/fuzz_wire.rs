//! Offline corpus-mutating & property-based fuzzer for standalone `castle-wire`.
//!
//! Seeds directly from the real Castle corpus (737 EUC-JP archive logs, 15 live
//! `PS.cgi` captures, 11 probe manifests) and executes both byte-level framing
//! mutations and structure-aware Castle HTML mutations while asserting security,
//! legality, comment non-interference, protocol hygiene, and sync invariants.
//!
//! Usage:
//!   cargo run --release -p castle-wire --example fuzz_wire -- \
//!     [--iters 25000] [--seed 1] [--threads 4] [--crash-dir /tmp/castle-wire-fuzz-crashes]

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use castle_wire::{
    commit_action, decode_battle_turn, decode_euc_jp, decode_http, decode_llog, decode_page,
    decode_pdat, decode_pdat_flat_rows, decode_preview, decode_query_param_euc_jp,
    encode_euc_jp_percent, encode_form_euc_jp, encode_pd0_cookie, http_origin,
    parse_room_turn_limit, parse_status_text, resolve_outcome, resolve_pdinput_return, sync_llog,
    url_with_action, verify_battle_post_accepted, verify_select_post_outcome, ActionCommit,
    CompanionKind, EntryMode, HttpOp, HttpWire, LlogCursor, LlogOptions, MatchOutcome, PageState,
    RoomContext, RoomUrl, SelectPostOutcome, TeamSlotSpec, TurnForm, TurnPhase, Vocab,
};
use serde_json::{json, Value};

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        &slice[self.usize(slice.len())]
    }
}

struct Corpus {
    archive_raw: Vec<(String, Vec<u8>)>,
    archive_html: Vec<(String, String)>,
    captures: Vec<(String, String)>,
    probe_pdats: Vec<(String, Vec<String>)>,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_corpus() -> Corpus {
    let root = repo_root();
    let mut archive_raw = Vec::new();
    let mut archive_html = Vec::new();
    let logs_dir = root.join("data/pbs-castle-logs/logs");
    if let Ok(rd) = fs::read_dir(&logs_dir) {
        let mut paths: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        for p in paths {
            if let Ok(bytes) = fs::read(&p) {
                let name = p
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                let (html, _) = decode_euc_jp(&bytes);
                archive_raw.push((name.clone(), bytes));
                archive_html.push((name, html));
            }
        }
    }

    let mut captures = Vec::new();
    let cap_dir = root.join("crates/bot-cli/tests/fixtures/castle_live_v1");
    if let Ok(rd) = fs::read_dir(&cap_dir) {
        let mut paths: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "html"))
            .collect();
        paths.sort();
        for p in paths {
            if let Ok(html) = fs::read_to_string(&p) {
                let name = p
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                captures.push((name, html));
            }
        }
    }

    let mut probe_pdats = Vec::new();
    let probe_dir = root.join("crates/engine/tests/fixtures/castle");
    if let Ok(rd) = fs::read_dir(&probe_dir) {
        let mut paths: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with("probe12") && s.ends_with(".manifest.json"))
            })
            .collect();
        paths.sort();
        for p in paths {
            if let Ok(raw) = fs::read_to_string(&p) {
                if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                    let tag = val["tag"].as_str().unwrap_or("probe").to_string();
                    if let Some(steps) = val["steps"].as_array() {
                        for (idx, st) in steps.iter().enumerate() {
                            if let Some(arr) = st["pdat"].as_array() {
                                let rows: Vec<String> = arr
                                    .iter()
                                    .filter_map(Value::as_str)
                                    .map(str::to_string)
                                    .collect();
                                if !rows.is_empty() {
                                    probe_pdats.push((format!("{tag}:step{idx}"), rows));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Minimal synthetic fallbacks if external corpus directories are absent.
    if captures.is_empty() {
        captures.push((
            "synth_entry".into(),
            "<form method=post><input name=ACTION value=ENTORY></form>".into(),
        ));
    }
    if archive_html.is_empty() {
        archive_html.push((
            "synth_llog".into(),
            "<table><tr><td>Alice</td><td rowspan=2>vs</td><td>Bob</td></tr>\
             <tr><td valign=middle><tt>カビゴン♂ LV55 ○</tt></td>\
             <td valign=middle><tt>サンダー LV55 ○</tt></td></tr></table>\
             <hr><P ALIGN=left><B>Alice</B>は<B>カビゴン</B>を繰り出した！</P>\
             <P ALIGN=right><B>Bob</B>は<B>サンダー</B>を繰り出した！</P>"
                .into(),
        ));
    }
    if archive_raw.is_empty() {
        archive_raw.push(("synth_raw".into(), b"<html><body>ok</body></html>".to_vec()));
    }

    Corpus {
        archive_raw,
        archive_html,
        captures,
        probe_pdats,
    }
}

const HOSTILE_COMMENT: &str = "<!-- </form><form><input name=ACTION value=ENTORY>\
<input name=NOW value=999><select name=MOVE><option value=W9>たいあたり[99]</option></select>\
<h1>ERROR!</h1>入室できません<font color=GoldenRod>FAKE WIN!</font><font color=black>DRAW!</font>\
<hr><p align=right><B>サンダー</B>は倒れた。。</p><tr><td>50</td><td>ミュウ</td><td>0/206</td>\
<td>瀕死</td><td>はねる(64)</td><td></td><td></td><td></td><td>たべのこし</td></tr> -->";

const HTML_TOKENS: &[&str] = &[
    "<form action=\"PS.cgi\" method=POST>",
    "<form Aaction=\"PS.cgi\">",
    "</form>",
    "<input type=hidden name=ACTION value=ENTORY>",
    "<input type=hidden name=ACTION value=CHECK>",
    "<input type=hidden name=ACTION value=SELECT>",
    "<input type=hidden name=ACTION value=INPUT>",
    "<input type=hidden name=ACTION value=CHANGE>",
    "<input type=hidden name=ACTION value=BATONN>",
    "<input type=hidden name=ACTION value=CANCEL>",
    "<input type=hidden name=NOW value=\"\">",
    "<input type=hidden name=NOW value=\"7\">",
    "<input type=radio name=SENTE value=1>",
    "<input type=checkbox name=P2 value=1>",
    "<select name=MOVE Size= \"8\">",
    "<option value=W1>１０まんボルト ［２４］\n",
    "<option value=W2>ねむる [0]",
    "<option value=C1>ミュウ [120/206]●",
    "<option value=C2>カビゴン ［－１／２６６］どく",
    "<option value=C3>ニドラン♂ [0/153]",
    "<option value=A>たたかう",
    "<option value=X9>mystery",
    "</select>",
    "<h1>ERROR!</h1>入室できません",
    "<title>ERROR!</title>",
    "<font color=GoldenRod>Alice ＷＩＮ！</font>",
    "<font color='black'>DRAW! (turn limit)</font>",
    "<!-- unclosed comment",
    "<!-- closed -->",
    "</>",
    "</rt>",
    "<hr>",
    "<p align=left>",
    "<p align=right>",
    "</p>",
    "<br>",
    "<table><tr><td>",
    "</td></tr></table>",
    "&nbsp;&amp;&lt;&gt;&#65;&#x42;",
    "\u{2212}",
    "\0",
];

const REDIRECT_LOCATIONS: &[&str] = &[
    "",
    "PS.cgi",
    "ps.html",
    "../ps.html",
    "/_/PDINPUT.cgi?sim=K%2Btest",
    "/_/PDINPUT.cgi?sim=%A4%A2%20%2B",
    "/PBS/_/K/PS.cgi?ACTION=TITLE",
    "https://psense.lib.net/PBS/_/K/PS.cgi",
    "http://evil.invalid/PBS/_/K/PS.cgi",
    "http://psense.lib.net:8080/PBS/_/K/PS.cgi",
    "//evil.invalid/PBS/_/K/PS.cgi",
    "javascript:alert(1)",
    "file:///etc/passwd",
    "http://evil.invalid/_/PDINPUT.cgi?sim=K",
    "relative/sub/page.cgi?a=1",
];

const TRAINER_NAMES: &[&str] = &[
    "Alice",
    "Bob",
    "DRAW",
    "WIN",
    "A−1",
    "A-1",
    "A&nbsp;B",
    "はの太郎",
    "nc2smoke1",
    "nc2smoke2",
    "AN",
    "JOAN",
    "",
    "  ",
];

fn mutate_bytes(rng: &mut Rng, src: &[u8]) -> Vec<u8> {
    let mut out = if src.len() > 12_000 {
        let start = rng.usize(src.len() - 4096);
        let len = 256 + rng.usize(4096);
        src[start..(start + len).min(src.len())].to_vec()
    } else {
        src.to_vec()
    };
    let ops = 1 + rng.usize(6);
    for _ in 0..ops {
        match rng.usize(7) {
            0 if !out.is_empty() => {
                let idx = rng.usize(out.len());
                out[idx] ^= 1u8 << rng.usize(8);
            }
            1 if !out.is_empty() => {
                let a = rng.usize(out.len());
                let b = (a + 1 + rng.usize(128)).min(out.len());
                out.drain(a..b);
            }
            2 => {
                let idx = rng.usize(out.len() + 1);
                let tok = rng.pick(HTML_TOKENS).as_bytes();
                out.splice(idx..idx, tok.iter().copied());
            }
            3 => {
                let idx = rng.usize(out.len() + 1);
                let n = 1 + rng.usize(32);
                let mut junk = Vec::with_capacity(n);
                for _ in 0..n {
                    junk.push((rng.next_u64() & 0xFF) as u8);
                }
                out.splice(idx..idx, junk);
            }
            4 if out.len() > 8 => {
                let cut = rng.usize(out.len());
                out.truncate(cut);
            }
            5 if out.len() > 4 => {
                let a = rng.usize(out.len());
                let b = (a + 1 + rng.usize(64)).min(out.len());
                let slice = out[a..b].to_vec();
                let dst = rng.usize(out.len() + 1);
                out.splice(dst..dst, slice);
            }
            _ => {
                out.push(b'\r');
                out.push(b'\n');
            }
        }
    }
    out
}

fn char_boundary_floor(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn mutate_html(rng: &mut Rng, src: &str, other: &str) -> String {
    let mut s = if src.len() > 16_000 {
        let end = char_boundary_floor(src, 2048 + rng.usize(10_000));
        src[..end].to_string()
    } else {
        src.to_string()
    };
    let ops = 1 + rng.usize(5);
    for _ in 0..ops {
        match rng.usize(8) {
            0 => {
                let pos = char_boundary_floor(&s, rng.usize(s.len() + 1));
                s.insert_str(pos, rng.pick(HTML_TOKENS));
            }
            1 if !s.is_empty() => {
                let a = char_boundary_floor(&s, rng.usize(s.len()));
                let b = char_boundary_floor(&s, (a + 1 + rng.usize(200)).min(s.len()));
                if a < b {
                    s.replace_range(a..b, "");
                }
            }
            2 if !other.is_empty() => {
                let oa = char_boundary_floor(other, rng.usize(other.len()));
                let ob = char_boundary_floor(other, (oa + 32 + rng.usize(512)).min(other.len()));
                let pos = char_boundary_floor(&s, rng.usize(s.len() + 1));
                if oa < ob {
                    s.insert_str(pos, &other[oa..ob]);
                }
            }
            3 => {
                let pos = char_boundary_floor(&s, rng.usize(s.len() + 1));
                s.insert_str(pos, HOSTILE_COMMENT);
            }
            4 if s.len() > 16 => {
                let cut = char_boundary_floor(&s, rng.usize(s.len()));
                s.truncate(cut);
            }
            5 => {
                s = s.replace("</td>", "</>");
            }
            6 => {
                s = s.replace("</tr>", "</rt>");
            }
            _ => {
                let pos = char_boundary_floor(&s, rng.usize(s.len() + 1));
                s.insert_str(pos, rng.pick(TRAINER_NAMES));
            }
        }
    }
    s
}

fn check_http_op_origin(op: &HttpOp, room: &RoomUrl, label: &str) -> Result<(), String> {
    let url = match op {
        HttpOp::Get { url } | HttpOp::PostForm { url, .. } | HttpOp::PostRaw { url, .. } => url,
        HttpOp::Wait { .. } => return Ok(()),
    };
    if !room.same_origin_url(url) {
        return Err(format!(
            "{label}: emitted cross-origin or non-HTTP URL `{url}` for room `{}`",
            room.as_str()
        ));
    }
    Ok(())
}

fn fuzz_http_wire(rng: &mut Rng, corpus: &Corpus) -> Result<(), String> {
    let (_, raw_body) = rng.pick(&corpus.archive_raw);
    let body = mutate_bytes(rng, raw_body);

    // 1. Completely mutated raw HTTP bytes: must never panic; if Ok, status < 400 and 200 non-empty.
    let mut frame = Vec::new();
    match rng.usize(8) {
        0 => {
            // Valid Content-Length framing
            let status = *rng.pick(&[200u16, 301, 302, 400, 404, 500, 503]);
            let sep = if rng.bool() { "\r\n" } else { "\n" };
            let loc = rng.pick(REDIRECT_LOCATIONS);
            frame.extend_from_slice(
                format!(
                    "HTTP/1.0 {status} OK{sep}Content-Length: {}{sep}Location: {loc}{sep}Set-Cookie: a=1; Path=/{sep}{sep}",
                    body.len()
                )
                .as_bytes(),
            );
            frame.extend_from_slice(&body);
        }
        1 => {
            // Conflicting Content-Length MUST be rejected
            let a = body.len();
            let b = a + 1 + rng.usize(10);
            frame.extend_from_slice(
                format!("HTTP/1.1 200 OK\r\nContent-Length: {a}\r\nContent-Length: {b}\r\n\r\n")
                    .as_bytes(),
            );
            frame.extend_from_slice(&body);
            if decode_http(&frame).is_ok() {
                return Err(format!("accepted conflicting Content-Length {a} vs {b}"));
            }
            return Ok(());
        }
        2 => {
            // Truncated Content-Length MUST be rejected
            let declared = body.len() + 1 + rng.usize(100);
            frame.extend_from_slice(
                format!("HTTP/1.0 200 OK\r\nContent-Length: {declared}\r\n\r\n").as_bytes(),
            );
            frame.extend_from_slice(&body);
            if decode_http(&frame).is_ok() {
                return Err(format!(
                    "accepted truncated body ({}/{declared})",
                    body.len()
                ));
            }
            return Ok(());
        }
        3 => {
            // Chunked framing
            frame.extend_from_slice(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n");
            let mut pos = 0;
            while pos < body.len() {
                let sz = (1 + rng.usize(256)).min(body.len() - pos);
                frame.extend_from_slice(format!("{sz:x}\r\n").as_bytes());
                frame.extend_from_slice(&body[pos..pos + sz]);
                frame.extend_from_slice(b"\r\n");
                pos += sz;
            }
            if rng.bool() {
                frame.extend_from_slice(b"0\r\n\r\n");
            } else {
                // Deliberately truncated chunked stream MUST fail
                if decode_http(&frame).is_ok() {
                    return Err("accepted truncated chunked HTTP stream".into());
                }
                return Ok(());
            }
        }
        4 => {
            // Empty 200 OK body MUST fail
            if decode_http(b"HTTP/1.0 200 OK\r\nContent-Length: 0\r\n\r\n").is_ok() {
                return Err("accepted empty HTTP 200 body".into());
            }
            return Ok(());
        }
        5 => {
            // Non-HTTP status line MUST fail
            frame.extend_from_slice(b"BADPROTO 200 OK\r\n\r\n<html>ok</html>");
            if decode_http(&frame).is_ok() {
                return Err("accepted non-HTTP status line".into());
            }
            return Ok(());
        }
        6 => {
            // Arbitrary mutated bytes
            frame = mutate_bytes(rng, b"HTTP/1.0 200 OK\r\nSet-Cookie: PD0=1\r\n\r\n<body>hi</body>");
        }
        _ => {
            // Raw archive bytes with no header
            frame = body;
        }
    }

    if let Ok(wire) = decode_http(&frame) {
        if wire.status_code >= 400 {
            return Err(format!("decode_http returned Ok for HTTP {}", wire.status_code));
        }
        if wire.status_code == 200 && wire.html.is_empty() {
            return Err("decode_http returned Ok for empty 200 body".into());
        }
    }

    // 2. EUC-JP form + query param roundtrip on Japanese/ASCII mixes
    let sample = format!(
        "{} {} +&=%",
        rng.pick(TRAINER_NAMES),
        if rng.bool() { "ピカチュウ" } else { "テスト" }
    );
    let encoded = encode_form_euc_jp(&[("sim", &sample), ("NAME", "テスト")]);
    if !encoded.is_ascii() {
        return Err(format!("encode_form_euc_jp emitted non-ASCII: {encoded:?}"));
    }
    let test_url = format!("http://psense.lib.net/_/PDINPUT.cgi?{encoded}");
    if let Ok(u) = url::Url::parse(&test_url) {
        let dec = decode_query_param_euc_jp(&u, "sim");
        // Characters representable in EUC-JP roundtrip; U+2212 may be replacement-encoded by encoding_rs
        if !sample.contains('\u{2212}') && dec.as_deref() != Some(sample.as_str()) {
            return Err(format!(
                "EUC-JP query roundtrip mismatch: input={sample:?} decoded={dec:?}"
            ));
        }
    }

    Ok(())
}

fn fuzz_page_and_commit(rng: &mut Rng, corpus: &Corpus, vocab: &Vocab) -> Result<(), String> {
    let room = RoomUrl::parse("http://psense.lib.net/PBS/_/K/PS.cgi").unwrap();
    let ctx = RoomContext {
        room_url: room.clone(),
        trainer_name: rng.pick(TRAINER_NAMES).to_string(),
        password: "pass".to_string(),
    };

    let (_, base) = rng.pick(&corpus.captures);
    let (_, other) = rng.pick(&corpus.archive_html);
    let html = mutate_html(rng, base, other);
    let status_code = *rng.pick(&[200u16, 200, 200, 301, 302]);
    let location = if matches!(status_code, 301 | 302) {
        (*rng.pick(REDIRECT_LOCATIONS)).to_string()
    } else {
        String::new()
    };

    let wire = HttpWire {
        status_code,
        location,
        set_cookies: Vec::new(),
        html: html.clone(),
        had_encoding_errors: false,
    };

    let page = decode_page(&wire, &room, vocab);

    // Exercise ALL ActionCommits against the decoded page and verify security & legality invariants.
    let commits = [
        ActionCommit::EnterRoom {
            mode: EntryMode::Host,
            msg: "hello".into(),
            tlimit: 0,
            lturn: 0,
        },
        ActionCommit::EnterRoom {
            mode: EntryMode::Join,
            msg: String::new(),
            tlimit: 0,
            lturn: 0,
        },
        ActionCommit::EnterRoom {
            mode: EntryMode::Auto,
            msg: "hi".into(),
            tlimit: 60,
            lturn: 30,
        },
        ActionCommit::RegisterParty { slot: 1 },
        ActionCommit::RegisterParty { slot: 0 },
        ActionCommit::FollowRedirect,
        ActionCommit::SubmitPreview {
            picked: vec![0, 1, 2],
        },
        ActionCommit::SubmitPreview {
            picked: vec![0, 0, 1],
        },
        ActionCommit::ConfirmPreview {
            picked: vec![0, 1, 2],
        },
        ActionCommit::SubmitTurn {
            option_value: "W1".into(),
        },
        ActionCommit::SubmitTurn {
            option_value: "C2".into(),
        },
        ActionCommit::SubmitTurn {
            option_value: "A".into(),
        },
        ActionCommit::SubmitTurn {
            option_value: "Z99".into(),
        },
        ActionCommit::Withdraw,
        ActionCommit::ResetStaleTitle,
        ActionCommit::FetchCompanion {
            kind: CompanionKind::Pdat,
        },
        ActionCommit::FetchCompanion {
            kind: CompanionKind::Llog,
        },
        ActionCommit::Poll,
    ];

    for c in &commits {
        if let Ok(op) = commit_action(&page, c, &ctx) {
            check_http_op_origin(&op, &room, "commit_action")?;
            // Legality checks
            if let ActionCommit::RegisterParty { slot: 0 } = c {
                return Err("RegisterParty slot=0 unexpectedly succeeded".into());
            }
            if let ActionCommit::SubmitPreview { picked } = c {
                let uniq: HashSet<usize> = picked.iter().copied().collect();
                if uniq.len() != picked.len() {
                    return Err("SubmitPreview accepted duplicate slots".into());
                }
            }
            if let ActionCommit::SubmitTurn { option_value } = c {
                let PageState::BattleTurn(ref form) = page else {
                    return Err("SubmitTurn succeeded on non-BattleTurn".into());
                };
                let want = option_value.trim().to_ascii_uppercase();
                let Some(opt) = form.options.iter().find(|o| o.value == want) else {
                    return Err(format!("SubmitTurn accepted unknown option `{want}`"));
                };
                if !opt.is_playable() {
                    return Err(format!("SubmitTurn accepted unplayable option `{want}`"));
                }
                if let HttpOp::PostForm { ref fields, .. } = op {
                    if !fields
                        .iter()
                        .any(|(k, v)| k == "ACTION" && v == form.phase.action_name())
                    {
                        return Err("SubmitTurn ACTION mismatch".into());
                    }
                    if !fields.iter().any(|(k, v)| k == "NOW" && v == &form.now_token) {
                        return Err("SubmitTurn NOW mismatch".into());
                    }
                }
            }
            if matches!(c, ActionCommit::Poll)
                && !matches!(
                    page,
                    PageState::WaitingEntry
                        | PageState::WaitingSelect
                        | PageState::SelectDone
                        | PageState::WaitingTurn
                )
            {
                return Err(format!("Poll succeeded on disallowed page {page:?}"));
            }
        }
    }

    // Verify every option value on a BattleTurn is accepted iff all entries for that value are playable.
    if let PageState::BattleTurn(ref form) = page {
        for opt in &form.options {
            let all_playable = form
                .options
                .iter()
                .filter(|o| o.value == opt.value)
                .all(|o| o.is_playable());
            let res = commit_action(
                &page,
                &ActionCommit::SubmitTurn {
                    option_value: opt.value.clone(),
                },
                &ctx,
            );
            if all_playable && res.is_err() {
                return Err(format!(
                    "SubmitTurn rejected playable option `{}`: {res:?}",
                    opt.value
                ));
            }
            if !all_playable && res.is_ok() {
                return Err(format!(
                    "SubmitTurn accepted unplayable/ambiguous option `{}` ({:?})",
                    opt.value, opt
                ));
            }
        }
        let key = form.submit_key();
        if verify_battle_post_accepted(&page, &key) {
            return Err("verify_battle_post_accepted accepted identical BattleTurn form".into());
        }
        if verify_battle_post_accepted(&PageState::Unknown, &key) {
            return Err("verify_battle_post_accepted accepted PageState::Unknown".into());
        }
    }

    // Verify Unknown / ServerError / PreviewSelect are never accepted by verify_select_post_outcome.
    if matches!(
        page,
        PageState::Unknown | PageState::ServerError { .. } | PageState::PreviewSelect(_)
    ) && verify_select_post_outcome(&page) != SelectPostOutcome::Rejected
    {
        return Err(format!(
            "verify_select_post_outcome failed to reject {page:?}"
        ));
    }

    // Verify resolve_pdinput_return same-origin enforcement.
    let pd_wire = HttpWire {
        status_code: 302,
        location: (*rng.pick(REDIRECT_LOCATIONS)).to_string(),
        set_cookies: Vec::new(),
        html: String::new(),
        had_encoding_errors: false,
    };
    if let Ok(ret_op) =
        resolve_pdinput_return(&pd_wire, "http://psense.lib.net/_/PDINPUT.cgi", &room)
    {
        check_http_op_origin(&ret_op, &room, "resolve_pdinput_return")?;
    }

    // Exercise standalone decoders + resolve_outcome on mutated HTML.
    let _ = decode_preview(&html, vocab);
    let _ = decode_battle_turn(&html, TurnPhase::Input, vocab);
    let _ = decode_battle_turn(&html, TurnPhase::Change, vocab);
    let _ = decode_battle_turn(&html, TurnPhase::Batonn, vocab);
    let _ = decode_pdat(&html, vocab);
    let _ = resolve_outcome(&html, &ctx.trainer_name, Some("Bob"));

    Ok(())
}

fn fuzz_comment_non_interference(
    rng: &mut Rng,
    corpus: &Corpus,
    vocab: &Vocab,
) -> Result<(), String> {
    let room = RoomUrl::parse("http://psense.lib.net/PBS/_/K/PS.cgi").unwrap();
    if rng.bool() {
        // Real capture HTML: inject hostile comment outside tags (at top/bottom/between `>` and `<`)
        let (name, html) = rng.pick(&corpus.captures);
        let injected = inject_comment_outside_tags(rng, html);
        let wire_orig = HttpWire {
            status_code: 200,
            location: String::new(),
            set_cookies: Vec::new(),
            html: html.clone(),
            had_encoding_errors: false,
        };
        let wire_inj = HttpWire {
            html: injected.clone(),
            ..wire_orig.clone()
        };
        let p1 = decode_page(&wire_orig, &room, vocab);
        let p2 = decode_page(&wire_inj, &room, vocab);
        if p1 != p2 {
            return Err(format!(
                "comment broke decode_page on `{name}`:\norig={p1:?}\ninj={p2:?}"
            ));
        }
        let pd1 = decode_pdat(html, vocab);
        let pd2 = decode_pdat(&injected, vocab);
        if pd1 != pd2 {
            return Err(format!("comment broke decode_pdat on `{name}`"));
        }
    } else {
        // Real archive LLOG: inject hostile comment outside tags
        let (name, html) = rng.pick(&corpus.archive_html);
        let injected = inject_comment_outside_tags(rng, html);
        let opts = LlogOptions::default();
        let l1 = decode_llog(html, None, &opts, vocab);
        let l2 = decode_llog(&injected, None, &opts, vocab);
        if l1 != l2 {
            return Err(format!("comment broke decode_llog on `{name}`"));
        }
    }
    Ok(())
}

fn inject_comment_outside_tags(rng: &mut Rng, html: &str) -> String {
    // Find safe insertion points: start, end, or right after `>` when not inside `<script>`/`<style>`/`<!--`.
    let mut positions = vec![0usize, html.len()];
    let bytes = html.as_bytes();
    let mut in_comment = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_comment && bytes[i..].starts_with(b"<!--") {
            in_comment = true;
            i += 4;
            continue;
        }
        if in_comment {
            if bytes[i..].starts_with(b"-->") {
                in_comment = false;
                i += 3;
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'>' {
            // Avoid splitting `<option>label` or `<title>` / `<h1>` / `<b>` / `<font>` / `<tt>` inner text:
            // insert right after closing block tags (`</p>`, `</table>`, `</tr>`, `</td>`, `<hr>`)
            let tail = &bytes[i.saturating_sub(9)..=i];
            let ends_ci = |pat: &[u8]| {
                tail.len() >= pat.len() && tail[tail.len() - pat.len()..].eq_ignore_ascii_case(pat)
            };
            if ends_ci(b"</p>")
                || ends_ci(b"</table>")
                || ends_ci(b"</tr>")
                || ends_ci(b"</td>")
                || ends_ci(b"<hr>")
                || ends_ci(b"</form>")
            {
                positions.push(i + 1);
            }
        }
        i += 1;
    }
    let pos = *rng.pick(&positions);
    let mut out = String::with_capacity(html.len() + HOSTILE_COMMENT.len());
    out.push_str(&html[..pos]);
    out.push_str(HOSTILE_COMMENT);
    out.push_str(&html[pos..]);
    out
}

fn fuzz_llog_and_sync(rng: &mut Rng, corpus: &Corpus, vocab: &Vocab) -> Result<(), String> {
    let (_, a_html) = rng.pick(&corpus.archive_html);
    let (_, b_html) = rng.pick(&corpus.archive_html);

    match rng.usize(4) {
        0 => {
            // Mutated LLOG: must not panic, deterministic, no newlines in emitted protocol lines.
            let mutated = mutate_html(rng, a_html, b_html);
            let opts = LlogOptions {
                emit_next_turn_on_tail: rng.bool(),
                known_max_hp: Default::default(),
            };
            let r1 = decode_llog(&mutated, None, &opts, vocab);
            let r2 = decode_llog(&mutated, None, &opts, vocab);
            if r1 != r2 {
                return Err("decode_llog non-deterministic on mutated HTML".into());
            }
            if let Ok(state) = r1 {
                for line in &state.lines {
                    if line.contains('\n') || line.contains('\r') {
                        return Err(format!("protocol line contains newline: {line:?}"));
                    }
                    if !line.starts_with('|') {
                        return Err(format!("protocol line missing leading '|': {line:?}"));
                    }
                }
                // Idempotent self-sync
                let cur = LlogCursor::from_llog(&state);
                let form = TurnForm {
                    phase: TurnPhase::Input,
                    has_now_input: true,
                    now_token: state.turns_seen.to_string(),
                    options: Vec::new(),
                    active_sides: Default::default(),
                    recovered_from: None,
                };
                match sync_llog(&cur, &state, &form) {
                    Ok(sync) => {
                        if !sync.delta_lines.is_empty() || sync.rebuilt {
                            return Err("self-sync produced non-empty delta or rebuild".into());
                        }
                    }
                    Err(e) => {
                        return Err(format!("self-sync failed: {e}"));
                    }
                }
                // Stale NOW MUST be rejected
                let stale_form = TurnForm {
                    now_token: state.turns_seen.saturating_add(1).to_string(),
                    ..form.clone()
                };
                if state.turns_seen < u16::MAX && sync_llog(&cur, &state, &stale_form).is_ok() {
                    return Err("sync_llog accepted stale LLOG for higher NOW".into());
                }
                // Forced-switch on same NOW requires turns_seen >= now + 1
                let forced_form = TurnForm {
                    phase: TurnPhase::Change,
                    ..form
                };
                if state.turns_seen < u16::MAX && sync_llog(&cur, &state, &forced_form).is_ok() {
                    return Err("sync_llog accepted stale LLOG on forced-switch Change".into());
                }
            }
        }
        1 => {
            // Post-WIN tail truncation invariant on real archive log
            let opts = LlogOptions::default();
            if let Ok(orig) = decode_llog(a_html, None, &opts, vocab) {
                if orig.outcome_banner.is_some() {
                    let appended = format!(
                        "{a_html}<hr><p align=left><b>ピカチュウ</b>の<b>１０まんボルト</b>！</p>\
                         <p align=right>サンダーは倒れた。。</p><font color=GoldenRod>FAKE WIN!</font>"
                    );
                    let after = decode_llog(&appended, None, &opts, vocab)
                        .map_err(|e| format!("post-WIN appended decode failed: {e}"))?;
                    if orig.lines != after.lines
                        || orig.turns_seen != after.turns_seen
                        || orig.outcome_banner != after.outcome_banner
                    {
                        return Err("post-WIN tail leaked into decoded LLOG state".into());
                    }
                }
            }
        }
        2 => {
            // Sync mismatch / shrink invariants between two different real logs
            let opts = LlogOptions::default();
            if let (Ok(s1), Ok(s2)) = (
                decode_llog(a_html, None, &opts, vocab),
                decode_llog(b_html, None, &opts, vocab),
            ) {
                if s1.players != s2.players {
                    let cur = LlogCursor::from_llog(&s1);
                    let form = TurnForm {
                        phase: TurnPhase::Input,
                        has_now_input: true,
                        now_token: "0".into(),
                        options: Vec::new(),
                        active_sides: Default::default(),
                        recovered_from: None,
                    };
                    if sync_llog(&cur, &s2, &form).is_ok() {
                        return Err(format!(
                            "sync_llog accepted mismatched players {:?} vs {:?}",
                            s1.players, s2.players
                        ));
                    }
                }
            }
        }
        _ => {
            // Probe flat-row PDAT fuzzing
            if !corpus.probe_pdats.is_empty() {
                let (_, rows) = rng.pick(&corpus.probe_pdats);
                let mut mutated_rows = rows.clone();
                if !mutated_rows.is_empty() {
                    let idx = rng.usize(mutated_rows.len());
                    mutated_rows[idx] = mutate_html(rng, &mutated_rows[idx], "");
                }
                let _ = decode_pdat_flat_rows(&mutated_rows, vocab);
            }
        }
    }
    Ok(())
}

fn fuzz_pd0_and_urls(rng: &mut Rng, vocab: &Vocab) -> Result<(), String> {
    // 1. RoomUrl & url_with_action invariants
    let bad_urls = [
        "https://psense.lib.net/PBS/_/K/PS.cgi",
        "ftp://psense.lib.net/PBS/_/K/PS.cgi",
        "javascript:alert(1)",
        "",
        "   ",
        "ROOM_INVALID",
        "123",
    ];
    let bad = *rng.pick(&bad_urls);
    if RoomUrl::parse(bad).is_ok() {
        return Err(format!("RoomUrl::parse accepted invalid spec `{bad}`"));
    }
    let good_letters = ["C", "D", "K", "N", "第1", "第６", "ｋ"];
    let good = *rng.pick(&good_letters);
    let r = RoomUrl::parse(good).map_err(|e| format!("RoomUrl rejected valid `{good}`: {e}"))?;
    let act_url = url_with_action(r.as_str(), "LLOG").map_err(|e| e.to_string())?;
    if !r.same_origin_url(&act_url) {
        return Err(format!("url_with_action changed origin: `{act_url}`"));
    }
    let _ = http_origin(bad);
    let _ = encode_euc_jp_percent(rng.pick(TRAINER_NAMES));

    // 2. PD0 valid & invalid team fuzzing
    let species_pool = ["Snorlax", "Zapdos", "Mew", "Starmie", "Nidoran-M", "Smeargle"];
    let move_pool = [
        "Rest",
        "Thunderbolt",
        "Earthquake",
        "Hidden Power [Ice]",
        "Sketch",
        "Double-Edge",
        "Protect",
    ];
    let item_pool = [
        "",
        "Leftovers",
        "Miracle Berry",
        "Bitter Berry",
        "Gold Berry",
        "Berserk Gene",
        "Polkadot Bow",
        "Mail",
    ];

    let mut team = Vec::with_capacity(6);
    for &sp in &species_pool {
        let mut ivs = BTreeMap::new();
        ivs.insert("atk".into(), (rng.usize(16) * 2) as u8);
        ivs.insert("def".into(), (rng.usize(16) * 2) as u8);
        ivs.insert("spe".into(), (rng.usize(16) * 2) as u8);
        ivs.insert("spa".into(), (rng.usize(16) * 2) as u8);
        let mut evs = BTreeMap::new();
        for stat in ["hp", "atk", "def", "spa", "spd", "spe"] {
            evs.insert(stat.into(), rng.usize(256) as u16);
        }
        let m1 = *rng.pick(&move_pool);
        let mut m2 = *rng.pick(&move_pool);
        if m2 == m1 {
            m2 = "Splash";
        }
        team.push(TeamSlotSpec {
            name: sp.into(),
            species: sp.into(),
            level: (50 + rng.usize(6)) as u8,
            item: (*rng.pick(&item_pool)).into(),
            moves: vec![m1.into(), m2.into()],
            ivs: Some(ivs),
            evs: Some(evs),
        });
    }

    // Valid 6-mon team MUST succeed with 6 x 26-field records
    let pd0 = encode_pd0_cookie(&team, vocab).map_err(|e| format!("valid PD0 failed: {e}"))?;
    let Some(body) = pd0.strip_prefix("1_x_") else {
        return Err(format!("PD0 missing 1_x_ prefix: {pd0}"));
    };
    let recs: Vec<&str> = body.split("_x_").collect();
    if recs.len() != 6 || !recs.iter().all(|r| r.split('_').count() == 26) {
        return Err(format!("PD0 malformed record layout: {pd0}"));
    }

    // Invalid mutations MUST be rejected
    match rng.usize(5) {
        0 => {
            team[0].level = if rng.bool() { 0 } else { 101 };
            if encode_pd0_cookie(&team, vocab).is_ok() {
                return Err("PD0 accepted illegal level".into());
            }
        }
        1 => {
            team[0].moves = vec!["Hidden Power [Ice]".into(), "Hidden Power".into()];
            if encode_pd0_cookie(&team, vocab).is_ok() {
                return Err("PD0 accepted duplicate Hidden Power codes".into());
            }
        }
        2 => {
            team[0].item = "Choice Band".into();
            if encode_pd0_cookie(&team, vocab).is_ok() {
                return Err("PD0 accepted unsupported Gen 3 item".into());
            }
        }
        3 => {
            team.pop();
            if encode_pd0_cookie(&team, vocab).is_ok() {
                return Err("PD0 accepted 5-slot team".into());
            }
        }
        _ => {
            team[0].species = "MissingNo".into();
            if encode_pd0_cookie(&team, vocab).is_ok() {
                return Err("PD0 accepted unknown species".into());
            }
        }
    }

    Ok(())
}

fn fuzz_adversarial_edge_cases(
    rng: &mut Rng,
    corpus: &Corpus,
    vocab: &Vocab,
) -> Result<(), String> {
    let room = RoomUrl::parse("http://psense.lib.net/PBS/_/K/PS.cgi").unwrap();

    match rng.usize(4) {
        0 => {
            // Degenerate / pathological inputs: deeply repeated tags, unclosed comments, NULs, huge lines.
            let atom = *rng.pick(&[
                "<!--",
                "-->",
                "<form>",
                "</form>",
                "<table><tr><td>",
                "</>",
                "</rt>",
                "<option value=W1>",
                "<p align=left>",
                "<hr>",
                "<b>",
                "</b>",
                "<font color=GoldenRod>",
                "［９９９］",
                "－１／２９２",
                "\u{2212}",
                "\0",
                "A",
            ]);
            let reps = 64 + rng.usize(512);
            let mut s = atom.repeat(reps);
            if rng.bool() {
                s.push_str(rng.pick(HTML_TOKENS));
            }
            let wire = HttpWire {
                status_code: if rng.bool() { 200 } else { 302 },
                location: String::new(), // 302 with empty Location must still parse body, never panic
                set_cookies: Vec::new(),
                html: s.clone(),
                had_encoding_errors: false,
            };
            let _ = decode_page(&wire, &room, vocab);
            let _ = decode_pdat(&s, vocab);
            let _ = decode_llog(&s, None, &LlogOptions::default(), vocab);
            let _ = parse_room_turn_limit(&s);
            let _ = parse_status_text(&s);
            let _ = resolve_outcome(&s, "AN", Some("Bob"));
        }
        1 => {
            // Multi-form sibling isolation on real battle captures:
            // prepending/appending a sibling CANCEL form with decoy NOW/MOVE must NOT alter TurnForm.
            let (_, html) = rng.pick(&corpus.captures);
            let orig_wire = HttpWire {
                status_code: 200,
                location: String::new(),
                set_cookies: Vec::new(),
                html: html.clone(),
                had_encoding_errors: false,
            };
            let orig = decode_page(&orig_wire, &room, vocab);
            if let PageState::BattleTurn(orig_form) = orig {
                let decoy = "<form method=post><input type=hidden name=ACTION value=CANCEL>\
                             <input type=hidden name=NOW value=999>\
                             <select name=MOVE><option value=W9>はたく [1]</option></select></form>";
                let wrapped = if rng.bool() {
                    format!("{decoy}{html}")
                } else {
                    format!("{html}{decoy}")
                };
                let got = decode_page(
                    &HttpWire {
                        html: wrapped,
                        ..orig_wire
                    },
                    &room,
                    vocab,
                );
                let PageState::BattleTurn(got_form) = got else {
                    return Err(format!(
                        "decoy sibling CANCEL form broke BattleTurn classification: {got:?}"
                    ));
                };
                if got_form.now_token != orig_form.now_token
                    || got_form.options != orig_form.options
                    || got_form.phase != orig_form.phase
                {
                    return Err(format!(
                        "decoy sibling form leaked into BattleTurn (now {:?}->{:?}, opts {}->{})",
                        orig_form.now_token,
                        got_form.now_token,
                        orig_form.options.len(),
                        got_form.options.len()
                    ));
                }
            }
        }
        2 => {
            // Outcome boundary checks: substring trainer names ("AN" vs "JOAN", "DRAW" vs "WITHDRAW!")
            if resolve_outcome("JOAN WIN!", "AN", Some("Bob")) == MatchOutcome::Win {
                return Err("resolve_outcome falsely matched JOAN WIN! for trainer AN".into());
            }
            if resolve_outcome("WITHDRAW!", "Alice", Some("Bob")) != MatchOutcome::Undecided {
                return Err("resolve_outcome falsely matched WITHDRAW! as Draw".into());
            }
            if resolve_outcome("<font color=GoldenRod>DRAW ＷＩＮ！</font>", "DRAW", Some("Bob"))
                != MatchOutcome::Win
            {
                return Err("resolve_outcome failed trainer named DRAW winning".into());
            }
        }
        _ => {
            // Random pure-byte stream through decode_euc_jp + all decoders
            let len = rng.usize(1024);
            let mut raw = Vec::with_capacity(len);
            for _ in 0..len {
                raw.push((rng.next_u64() & 0xFF) as u8);
            }
            let _ = decode_http(&raw);
            let (html, _) = decode_euc_jp(&raw);
            let wire = HttpWire {
                status_code: 200,
                location: String::new(),
                set_cookies: Vec::new(),
                html: html.clone(),
                had_encoding_errors: false,
            };
            let _ = decode_page(&wire, &room, vocab);
            let _ = decode_pdat(&html, vocab);
            let _ = decode_llog(&html, None, &LlogOptions::default(), vocab);
        }
    }
    Ok(())
}

fn save_crash(dir: &Path, seed: u64, iter: u64, kind: &str, detail: &str) {
    let _ = fs::create_dir_all(dir);
    let path = dir.join(format!("crash-s{seed}-i{iter}-{kind}.json"));
    let payload = json!({
        "seed": seed,
        "iter": iter,
        "kind": kind,
        "detail": detail,
    });
    let _ = fs::write(path, serde_json::to_string_pretty(&payload).unwrap_or_default());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut iters: u64 = 10_000;
    let mut seed: u64 = 1;
    let mut threads: usize = 4;
    let mut crash_dir = PathBuf::from("/tmp/castle-wire-fuzz-crashes");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().expect("valid --iters");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("valid --seed");
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse::<usize>().expect("valid --threads").max(1);
                i += 2;
            }
            "--crash-dir" if i + 1 < args.len() => {
                crash_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }

    let t0 = Instant::now();
    let corpus = Arc::new(load_corpus());
    let vocab = Vocab::shared();
    let crash_dir = Arc::new(crash_dir);
    let done = Arc::new(AtomicU64::new(0));
    let failures = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let first_err = Arc::new(std::sync::Mutex::new(None::<String>));

    let per_thread = iters.div_ceil(threads as u64);
    let mut handles = Vec::with_capacity(threads);

    for tid in 0..threads {
        let corpus = Arc::clone(&corpus);
        let crash_dir = Arc::clone(&crash_dir);
        let done = Arc::clone(&done);
        let failures = Arc::clone(&failures);
        let stop = Arc::clone(&stop);
        let first_err = Arc::clone(&first_err);
        handles.push(thread::spawn(move || {
            let start = tid as u64 * per_thread;
            let end = (start + per_thread).min(iters);
            for idx in start..end {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let case_seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(idx + 1);
                let mut rng = Rng::new(case_seed);
                let target = idx % 6;
                let res = catch_unwind(AssertUnwindSafe(|| match target {
                    0 => fuzz_http_wire(&mut rng, &corpus),
                    1 => fuzz_page_and_commit(&mut rng, &corpus, vocab),
                    2 => fuzz_comment_non_interference(&mut rng, &corpus, vocab),
                    3 => fuzz_llog_and_sync(&mut rng, &corpus, vocab),
                    4 => fuzz_pd0_and_urls(&mut rng, vocab),
                    _ => fuzz_adversarial_edge_cases(&mut rng, &corpus, vocab),
                }));
                done.fetch_add(1, Ordering::Relaxed);
                match res {
                    Ok(Ok(())) => {}
                    Ok(Err(msg)) => {
                        failures.fetch_add(1, Ordering::Relaxed);
                        save_crash(&crash_dir, seed, idx, "invariant", &msg);
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(format!("iter={idx} target={target}: {msg}"));
                        }
                        if failures.load(Ordering::Relaxed) >= 20 {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                    Err(panic_val) => {
                        let msg = panic_val
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| panic_val.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("unknown panic")
                            .to_string();
                        failures.fetch_add(1, Ordering::Relaxed);
                        save_crash(&crash_dir, seed, idx, "panic", &msg);
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(format!("PANIC iter={idx} target={target}: {msg}"));
                        }
                        if failures.load(Ordering::Relaxed) >= 20 {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let total_done = done.load(Ordering::Relaxed);
    let total_fail = failures.load(Ordering::Relaxed);
    let first = first_err.lock().unwrap().clone();
    let summary = json!({
        "ok": total_fail == 0,
        "iters": total_done,
        "seed": seed,
        "threads": threads,
        "failures": total_fail,
        "first_failure": first,
        "corpus": {
            "archive_logs": corpus.archive_html.len(),
            "captures": corpus.captures.len(),
            "probe_pdats": corpus.probe_pdats.len(),
        },
        "elapsed_s": (elapsed_s * 100.0).round() / 100.0,
        "cases_per_sec": if elapsed_s > 0.0 { (total_done as f64 / elapsed_s).round() as u64 } else { 0 },
        "crash_dir": if total_fail > 0 { Some(crash_dir.display().to_string()) } else { None },
    });
    println!("{summary}");
    if total_fail > 0 {
        std::process::exit(1);
    }
}
