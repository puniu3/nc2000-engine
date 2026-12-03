//! Standalone CLI for Gym Leader's Castle (`PS.cgi` / `PDINPUT.cgi`) pure wire codec & parser.
//!
//! Emits deterministic JSON / PS protocol lines to stdout with non-zero exit on error.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

use castle_wire::{
    commit_action, decode_euc_jp, decode_http, decode_llog, decode_page, decode_pdat,
    encode_pd0_cookie, extract_page_features, structural_fingerprint, sync_llog, ActionCommit,
    HttpWire, LlogCursor, LlogOptions, RoomContext, RoomUrl, TeamSlotSpec, TurnForm, TurnPhase,
    Vocab,
};
use serde_json::{json, Value};

const USAGE: &str = "\
castle-wire — standalone Gym Leader's Castle (PS.cgi / PDINPUT.cgi) wire parser & codec

Usage:
  castle-wire decode-http [--file PATH]
  castle-wire decode-page --room-url URL [--status 200] [--location STR] [--euc-jp] [--file PATH]
  castle-wire decode-pdat [--euc-jp] [--file PATH]
  castle-wire decode-llog [--emit-next-turn] [--euc-jp] [--format json|ps] [--file PATH]
  castle-wire commit --room-url URL --name NAME --pass PASS --commit-json JSON [--status 200] [--location STR] [--euc-jp] [--file PATH]
  castle-wire encode-pd0 [--file TEAM_JSON]
  castle-wire fingerprint --room-url URL [--status 200] [--location STR] [--euc-jp] [--file PATH]
  castle-wire verify-corpus --dir DIR [--incremental] [--strict]";

fn read_input_bytes(file: Option<&PathBuf>) -> Result<Vec<u8>, String> {
    if let Some(p) = file {
        fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))
    } else {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("read stdin: {e}"))?;
        Ok(buf)
    }
}

fn read_html(file: Option<&PathBuf>, euc_jp: bool) -> Result<(String, bool), String> {
    let bytes = read_input_bytes(file)?;
    if euc_jp {
        Ok(decode_euc_jp(&bytes))
    } else {
        match String::from_utf8(bytes) {
            Ok(s) => Ok((s, false)),
            Err(e) => {
                let raw = e.into_bytes();
                Ok(decode_euc_jp(&raw))
            }
        }
    }
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn cmd_decode_http(args: &[String]) -> Result<(), String> {
    let mut file = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--file" => file = Some(PathBuf::from(next_arg(args, &mut i, "--file")?)),
            other => return Err(format!("unknown arg `{other}`")),
        }
        i += 1;
    }
    let bytes = read_input_bytes(file.as_ref())?;
    let wire = decode_http(&bytes).map_err(|e| e.to_string())?;
    println!("{}", serde_json::to_string(&wire).unwrap());
    Ok(())
}

fn cmd_decode_page(args: &[String]) -> Result<(), String> {
    let mut room_url = None;
    let mut status = 200u16;
    let mut location = String::new();
    let mut euc_jp = false;
    let mut file = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--room-url" => room_url = Some(next_arg(args, &mut i, "--room-url")?.to_string()),
            "--status" => {
                status = next_arg(args, &mut i, "--status")?
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --status: {e}"))?;
            }
            "--location" => location = next_arg(args, &mut i, "--location")?.to_string(),
            "--euc-jp" => euc_jp = true,
            "--file" => file = Some(PathBuf::from(next_arg(args, &mut i, "--file")?)),
            other => return Err(format!("unknown arg `{other}`")),
        }
        i += 1;
    }
    let room_url = RoomUrl::parse(room_url.as_deref().ok_or("missing --room-url")?)
        .map_err(|e| e.to_string())?;
    let (html, bad) = if matches!(status, 301 | 302) && !location.trim().is_empty() {
        (String::new(), false)
    } else {
        read_html(file.as_ref(), euc_jp)?
    };
    let wire = HttpWire {
        status_code: status,
        location,
        set_cookies: Vec::new(),
        html,
        had_encoding_errors: bad,
    };
    let state = decode_page(&wire, &room_url, Vocab::shared());
    println!("{}", serde_json::to_string(&state).unwrap());
    Ok(())
}

fn cmd_decode_pdat(args: &[String]) -> Result<(), String> {
    let mut euc_jp = false;
    let mut file = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--euc-jp" => euc_jp = true,
            "--file" => file = Some(PathBuf::from(next_arg(args, &mut i, "--file")?)),
            other => return Err(format!("unknown arg `{other}`")),
        }
        i += 1;
    }
    let (html, _) = read_html(file.as_ref(), euc_jp)?;
    let pdat = decode_pdat(&html, Vocab::shared()).map_err(|e| e.to_string())?;
    println!("{}", serde_json::to_string(&pdat).unwrap());
    Ok(())
}

fn cmd_decode_llog(args: &[String]) -> Result<(), String> {
    let mut emit_next_turn = false;
    let mut euc_jp = false;
    let mut format = "json".to_string();
    let mut file = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--emit-next-turn" => emit_next_turn = true,
            "--euc-jp" => euc_jp = true,
            "--format" => format = next_arg(args, &mut i, "--format")?.to_string(),
            "--file" => file = Some(PathBuf::from(next_arg(args, &mut i, "--file")?)),
            other => return Err(format!("unknown arg `{other}`")),
        }
        i += 1;
    }
    let (html, _) = read_html(file.as_ref(), euc_jp)?;
    let opts = LlogOptions {
        emit_next_turn_on_tail: emit_next_turn,
        ..Default::default()
    };
    let state = decode_llog(&html, None, &opts, Vocab::shared()).map_err(|e| e.to_string())?;
    match format.as_str() {
        "json" => println!("{}", serde_json::to_string(&state).unwrap()),
        "ps" => {
            for line in &state.lines {
                println!("{line}");
            }
        }
        other => return Err(format!("unknown --format `{other}` (expected json | ps)")),
    }
    Ok(())
}

fn cmd_commit(args: &[String]) -> Result<(), String> {
    let mut room_url = None;
    let mut name = None;
    let mut pass = None;
    let mut commit_json = None;
    let mut status = 200u16;
    let mut location = String::new();
    let mut euc_jp = false;
    let mut file = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--room-url" => room_url = Some(next_arg(args, &mut i, "--room-url")?.to_string()),
            "--name" => name = Some(next_arg(args, &mut i, "--name")?.to_string()),
            "--pass" => pass = Some(next_arg(args, &mut i, "--pass")?.to_string()),
            "--commit-json" => {
                commit_json = Some(next_arg(args, &mut i, "--commit-json")?.to_string())
            }
            "--status" => {
                status = next_arg(args, &mut i, "--status")?
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --status: {e}"))?;
            }
            "--location" => location = next_arg(args, &mut i, "--location")?.to_string(),
            "--euc-jp" => euc_jp = true,
            "--file" => file = Some(PathBuf::from(next_arg(args, &mut i, "--file")?)),
            other => return Err(format!("unknown arg `{other}`")),
        }
        i += 1;
    }
    let room_url = RoomUrl::parse(room_url.as_deref().ok_or("missing --room-url")?)
        .map_err(|e| e.to_string())?;
    let commit: ActionCommit = serde_json::from_str(
        commit_json
            .as_deref()
            .ok_or("missing --commit-json")?,
    )
    .map_err(|e| format!("parse --commit-json: {e}"))?;
    let (html, bad) = if matches!(status, 301 | 302) && !location.trim().is_empty() {
        (String::new(), false)
    } else {
        read_html(file.as_ref(), euc_jp)?
    };
    let wire = HttpWire {
        status_code: status,
        location,
        set_cookies: Vec::new(),
        html,
        had_encoding_errors: bad,
    };
    let page = decode_page(&wire, &room_url, Vocab::shared());
    let ctx = RoomContext {
        room_url,
        trainer_name: name.ok_or("missing --name")?,
        password: pass.ok_or("missing --pass")?,
    };
    let op = commit_action(&page, &commit, &ctx).map_err(|e| e.to_string())?;
    println!("{}", serde_json::to_string(&op).unwrap());
    Ok(())
}

fn cmd_encode_pd0(args: &[String]) -> Result<(), String> {
    let mut file = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--file" => file = Some(PathBuf::from(next_arg(args, &mut i, "--file")?)),
            other => return Err(format!("unknown arg `{other}`")),
        }
        i += 1;
    }
    let raw = String::from_utf8(read_input_bytes(file.as_ref())?)
        .map_err(|e| format!("invalid UTF-8 team JSON: {e}"))?;
    let team: Vec<TeamSlotSpec> =
        serde_json::from_str(&raw).map_err(|e| format!("parse team JSON: {e}"))?;
    let pd0 = encode_pd0_cookie(&team, Vocab::shared()).map_err(|e| e.to_string())?;
    println!("{}", json!({ "pd0": pd0 }));
    Ok(())
}

fn cmd_verify_corpus(args: &[String]) -> Result<(), String> {
    let mut dir = None;
    let mut incremental = false;
    let mut strict = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => dir = Some(PathBuf::from(next_arg(args, &mut i, "--dir")?)),
            "--incremental" => incremental = true,
            "--strict" => strict = true,
            other => return Err(format!("unknown arg `{other}`")),
        }
        i += 1;
    }
    let dir = dir.ok_or("missing --dir")?;
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "html"))
        .collect();
    files.sort();

    let vocab = Vocab::shared();
    let re_hr = regex::Regex::new(r"(?i)<hr[^>]*>").unwrap();
    let mut parse_errors = 0usize;
    let mut encoding_errors = 0usize;
    let mut unknown_total = 0usize;
    let mut incremental_rebuilds = 0usize;
    let mut incremental_errors = 0usize;
    let mut turns_total = 0usize;
    let mut traps_total: BTreeMap<String, usize> = BTreeMap::new();
    let mut samples: Vec<Value> = Vec::new();

    for path in &files {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let (html, bad) = decode_euc_jp(&bytes);
        if bad {
            encoding_errors += 1;
        }
        let state = match decode_llog(&html, None, &LlogOptions::default(), vocab) {
            Ok(s) => s,
            Err(e) => {
                parse_errors += 1;
                if samples.len() < 10 {
                    samples.push(json!({"file": path.file_name().unwrap().to_string_lossy(), "err": e.to_string()}));
                }
                continue;
            }
        };
        turns_total += state.turns_seen as usize;
        if !state.unknown_lines.is_empty() {
            unknown_total += state.unknown_lines.len();
            if samples.len() < 10 {
                samples.push(json!({
                    "file": path.file_name().unwrap().to_string_lossy(),
                    "unknown": state.unknown_lines.iter().take(5).collect::<Vec<_>>(),
                }));
            }
        }
        for (k, v) in &state.traps_seen {
            *traps_total.entry(k.clone()).or_insert(0) += *v;
        }

        if incremental {
            // Slice raw HTML at `<hr>` boundaries across completed non-terminal turns with
            // live in-game footer (`データ／戻る`) appended, verifying zero rebuilds!
            let segs: Vec<&str> = re_hr.split(&html).collect();
            let non_terminal_limit = (state.turns_seen as usize).saturating_sub(1);
            if segs.len() >= 2 {
                let mut acc = segs[0].to_string();
                let mut cursor: Option<LlogCursor> = None;
                let opts = LlogOptions {
                    emit_next_turn_on_tail: true,
                    ..Default::default()
                };
                let end_k = (1 + non_terminal_limit).min(segs.len() - 1);
                for (offset, seg) in segs[1..=end_k].iter().enumerate() {
                    let k = offset + 1;
                    acc.push_str("<hr>");
                    acc.push_str(seg);
                    let live_slice = format!(
                        "{acc}<p align=\"right\"><a href=\"PS.cgi?ACTION=PDAT\">データ</a>／<a href=\"PS.cgi?ACTION=SLOG\">戻る</a></p></body></html>"
                    );
                    match decode_llog(&live_slice, None, &opts, vocab) {
                        Ok(st) => {
                            let turn_num = k.saturating_sub(1);
                            let dummy_form = TurnForm {
                                phase: TurnPhase::Input,
                                has_now_input: true,
                                now_token: if turn_num == 0 {
                                    String::new()
                                } else {
                                    turn_num.to_string()
                                },
                                options: Vec::new(),
                                active_sides: Default::default(),
                                recovered_from: None,
                            };
                            if let Some(cur) = cursor.as_ref() {
                                match sync_llog(cur, &st, &dummy_form) {
                                    Ok(sync) => {
                                        if sync.rebuilt {
                                            incremental_rebuilds += 1;
                                            if samples.len() < 10 {
                                                samples.push(json!({
                                                    "file": path.file_name().unwrap().to_string_lossy(),
                                                    "turn": turn_num,
                                                    "rebuilt": true,
                                                }));
                                            }
                                        }
                                        cursor = Some(sync.next_cursor);
                                    }
                                    Err(e) => {
                                        incremental_errors += 1;
                                        if samples.len() < 10 {
                                            samples.push(json!({
                                                "file": path.file_name().unwrap().to_string_lossy(),
                                                "turn": turn_num,
                                                "sync_err": e.to_string(),
                                            }));
                                        }
                                    }
                                }
                            } else {
                                cursor = Some(LlogCursor::from_llog(&st));
                            }
                        }
                        Err(e) => {
                            incremental_errors += 1;
                            if samples.len() < 10 {
                                samples.push(json!({
                                    "file": path.file_name().unwrap().to_string_lossy(),
                                    "slice": k,
                                    "err": e.to_string(),
                                }));
                            }
                        }
                    }
                }
            }
        }
    }

    let ok = parse_errors == 0
        && encoding_errors == 0
        && unknown_total == 0
        && incremental_rebuilds == 0
        && incremental_errors == 0;
    let _ = strict;

    let summary = json!({
        "ok": ok,
        "files": files.len(),
        "turns": turns_total,
        "parse_errors": parse_errors,
        "encoding_errors": encoding_errors,
        "unknown_lines": unknown_total,
        "incremental": incremental,
        "incremental_rebuilds": incremental_rebuilds,
        "incremental_errors": incremental_errors,
        "traps": traps_total,
        "samples": samples,
    });
    println!("{summary}");
    if ok {
        Ok(())
    } else {
        Err("corpus verification failed".to_string())
    }
}

fn cmd_fingerprint(args: &[String]) -> Result<(), String> {
    let mut room_url = None;
    let mut status = 200u16;
    let mut location = String::new();
    let mut euc_jp = false;
    let mut file = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--room-url" => room_url = Some(next_arg(args, &mut i, "--room-url")?.to_string()),
            "--status" => {
                status = next_arg(args, &mut i, "--status")?
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --status: {e}"))?;
            }
            "--location" => location = next_arg(args, &mut i, "--location")?.to_string(),
            "--euc-jp" => euc_jp = true,
            "--file" => file = Some(PathBuf::from(next_arg(args, &mut i, "--file")?)),
            other => return Err(format!("unknown arg `{other}`")),
        }
        i += 1;
    }
    let room_url = RoomUrl::parse(room_url.as_deref().ok_or("missing --room-url")?)
        .map_err(|e| e.to_string())?;
    let (html, bad) = if matches!(status, 301 | 302) && !location.trim().is_empty() {
        (String::new(), false)
    } else {
        read_html(file.as_ref(), euc_jp)?
    };
    let wire = HttpWire {
        status_code: status,
        location,
        set_cookies: Vec::new(),
        html: html.clone(),
        had_encoding_errors: bad,
    };
    let state = decode_page(&wire, &room_url, Vocab::shared());
    let fp = structural_fingerprint(&wire, &room_url, Vocab::shared());
    let features = extract_page_features(&html);
    println!(
        "{}",
        json!({
            "fingerprint": fp,
            "page": state,
            "actions": features.action_values,
            "inputs": features.input_names,
            "selects": features.select_names,
            "submits": features.submit_values,
            "has_meta_refresh": features.has_meta_refresh,
            "has_action_end_link": features.has_action_end_link,
        })
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        println!("{USAGE}");
        return;
    }
    let res = match args[0].as_str() {
        "decode-http" => cmd_decode_http(&args[1..]),
        "decode-page" => cmd_decode_page(&args[1..]),
        "decode-pdat" => cmd_decode_pdat(&args[1..]),
        "decode-llog" => cmd_decode_llog(&args[1..]),
        "commit" => cmd_commit(&args[1..]),
        "encode-pd0" => cmd_encode_pd0(&args[1..]),
        "fingerprint" => cmd_fingerprint(&args[1..]),
        "verify-corpus" => cmd_verify_corpus(&args[1..]),
        other => Err(format!("unknown subcommand `{other}`\n\n{USAGE}")),
    };
    if let Err(e) = res {
        eprintln!("[castle-wire] error: {e}");
        std::process::exit(1);
    }
}
