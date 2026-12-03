//! Stateless Gym Leader's Castle (`PS.cgi`) `LLOG` -> Canonical PS Protocol transpiler
//! and authoritative Castle `|request|` + `ActionTable` builder.
//!
//! Architectural invariant: this module contains **ZERO** Gen 2 / Castle battle simulation
//! rules (no boosts, no volatiles, no Baton Pass inheritance, no status-drop companions,
//! no deductive item exclusions, no HP-type inference, no timer counters). Every game rule
//! executes once inside `nc2000_bot::ProtocolAgent` (`ProtocolTracker` + `Observer`).

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use nc2000_bot::ProtocolTracker;
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex};
use nc2000_engine::state::Status;
use regex::Regex;
use serde_json::{json, Value};

use crate::assets::raw_dex_json;
use crate::castle::page::{
    fold_fullwidth_ascii, jp_dict, norm_jp, norm_jp_keep_gender, parse_team_preview_html,
    strip_html_comments, strip_html_tags, JpDict, OptionKind, ParsedBattleTurn, ParsedPdat,
    ParsedPreview, PbsOption, PreviewMonInfo,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnPhase {
    /// Regular turn move/switch selection (`ACTION=INPUT`).
    Input,
    /// Post-faint forced replacement switch (`ACTION=CHANGE`).
    Change,
    /// Mid-turn Baton Pass switch while the user is still alive (`ACTION=BATONN`).
    Batonn,
}

impl TurnPhase {
    pub fn is_force_switch(self) -> bool {
        matches!(self, Self::Change | Self::Batonn)
    }
}

#[derive(Clone, Debug, Default)]
pub struct TranspileOptions {
    /// Emit trailing `|upkeep|` + `|turn|{N+1}` after the last parsed turn segment.
    /// Set `true` for normal `ACTION=INPUT` move turns; `false` for mid-turn forced
    /// switches (`ACTION=CHANGE` / `ACTION=BATONN`) or completed archived logs.
    pub emit_next_turn_on_tail: bool,
    /// Known exact `max_hp` per `(side, roster_slot)` observed from the live HTML top table,
    /// allowing exact `cur/max` on `|switch|` even before a mon's first `LLOG` HP line.
    pub known_max_hp: [HashMap<usize, i32>; 2],
}

#[derive(Clone, Debug)]
pub struct TranspiledLlog {
    pub players: [String; 2],
    pub rosters: [Vec<PreviewMonInfo>; 2],
    /// Canonical PS protocol lines ready for `ProtocolAgent::push_line`.
    pub lines: Vec<String>,
    /// Number of non-empty turn segments (`1..=turns_seen`) parsed from `LLOG`.
    pub turns_seen: u16,
    /// Final tracked active roster slot per side (`0` = P1, `1` = P2).
    pub active_slot: [Option<usize>; 2],
    /// Whether each `(side, roster_slot)` appeared in `LLOG`.
    pub appeared: [Vec<bool>; 2],
    /// Final tracked `(cur_hp, max_hp)` per `(side, roster_slot)` when `max_hp` is confirmed.
    pub last_hp: [Vec<Option<(i32, i32)>>; 2],
    /// Final tracked exact `cur_hp` per `(side, roster_slot)` (even when `max_hp` is unknown).
    pub last_cur_hp: [Vec<Option<i32>>; 2],
    /// Whether each `(side, roster_slot)` fainted in `LLOG`.
    pub fainted: [Vec<bool>; 2],
    /// Tracked item state overrides from `LLOG` (`Some("")` = consumed/stolen, `Some(id)` = gained).
    pub item_override: [Vec<Option<String>>; 2],
    /// Non-empty lines that matched no known `PS.cgi` template (for telemetry / tests).
    pub unrecognized_lines: Vec<String>,
}

/// Emit `|poke|` preview lines + `|teampreview|3` from `ParsedPreview` (used at Team Preview
/// before `LLOG` exists).
pub fn preview_protocol_lines(preview: &ParsedPreview) -> Vec<String> {
    let mut out = Vec::with_capacity(preview.p1_mons.len() + preview.p2_mons.len() + 2);
    for (s_idx, mons) in [&preview.p1_mons, &preview.p2_mons].into_iter().enumerate() {
        let side_tag = if s_idx == 0 { "p1" } else { "p2" };
        for m in mons {
            let det = format_details(m);
            let item = if m.item_flag { "item" } else { "" };
            out.push(format!("|poke|{side_tag}|{det}|{item}"));
        }
    }
    out.push("|teampreview|3".to_string());
    out
}

fn format_details(m: &PreviewMonInfo) -> String {
    if m.gender.is_empty() {
        format!("{}, L{}", m.species, m.level)
    } else {
        format!("{}, L{}, {}", m.species, m.level, m.gender)
    }
}

fn format_ident(side_idx: usize, mon: &PreviewMonInfo) -> String {
    let slot_tag = if side_idx == 0 { "p1a" } else { "p2a" };
    format!("{slot_tag}: {}", mon.species)
}

#[derive(Clone, Debug)]
struct ParsedLine {
    text: String,
    bolds: Vec<String>,
}

#[derive(Clone, Debug)]
struct ParsedBlock {
    align: Option<usize>,
    alt_side: Option<usize>,
    lines: Vec<ParsedLine>,
}

/// Strip post-WIN double-POST tails and trailing `戻る` footer (matches `pbs-shadow-replay.py`).
/// Returns `(trimmed_html, has_win_banner)` while matching strictly inside one `<font>` element.
fn trim_llog_body(raw_html: &str) -> (String, bool) {
    static RE_END: OnceLock<Regex> = OnceLock::new();
    static RE_WIN: OnceLock<Regex> = OnceLock::new();
    static RE_BACK: OnceLock<Regex> = OnceLock::new();
    let re_end = RE_END.get_or_init(|| {
        Regex::new(r#"(?is)<font[^>]*color\s*=\s*["']?(?:goldenrod|black)["']?[^>]*>[^<]*(?:ＷＩＮ|ＤＲＡＷ|\bWIN!|\bWIN\b|\bDRAW\b)[^<]*</font>"#).unwrap()
    });
    let re_win = RE_WIN.get_or_init(|| {
        Regex::new(r#"(?is)<font[^>]*color\s*=\s*["']?(?:goldenrod|black)["']?[^>]*>[^<]*(?:ＷＩＮ|\bWIN!|\bWIN\b)[^<]*</font>"#).unwrap()
    });
    let re_back = RE_BACK.get_or_init(|| {
        Regex::new(
            r#"(?is)<p\s+align\s*=\s*["']?right["']?[^>]*>\s*(?:<a\b[^>]*\bhref\s*=\s*["']?ps\.cgi\?action=pdat["']?[^>]*>\s*データ\s*</a>\s*[／/]\s*<a\b[^>]*\bhref\s*=\s*["']?ps\.cgi\?action=slog["']?[^>]*>\s*戻る\s*</a>|<a\b[^>]*\bhref\s*=\s*["']?ps\.html["']?[^>]*>\s*戻る\s*</a>)\s*</p>.*"#,
        )
        .unwrap()
    });
    let normalized = strip_html_comments(raw_html).replace('\u{2212}', "ー");
    let has_win_banner = re_win.is_match(&normalized);
    let cut = if let Some(m) = re_end.find(&normalized) {
        &normalized[..m.start()]
    } else {
        &normalized[..]
    };
    (re_back.replace(cut, "").into_owned(), has_win_banner)
}

fn parse_turn_blocks(seg_html: &str, players: &[String; 2]) -> Vec<ParsedBlock> {
    static RE_P: OnceLock<Regex> = OnceLock::new();
    static RE_ALT: OnceLock<Regex> = OnceLock::new();
    static RE_IMG: OnceLock<Regex> = OnceLock::new();
    static RE_BR_NL: OnceLock<Regex> = OnceLock::new();
    static RE_B: OnceLock<Regex> = OnceLock::new();

    let re_p = RE_P.get_or_init(|| {
        Regex::new(r#"(?is)<p\s+align\s*=\s*["']?(left|right|center)["']?[^>]*>(.*?)</p>"#).unwrap()
    });
    let re_alt = RE_ALT.get_or_init(|| Regex::new(r#"(?i)alt\s*=\s*"([^"]*)""#).unwrap());
    let re_img = RE_IMG.get_or_init(|| Regex::new(r"(?i)<img[^>]*>").unwrap());
    let re_br_nl = RE_BR_NL.get_or_init(|| Regex::new(r"(?i)<br\s*/?>|\r?\n").unwrap());
    let re_b = RE_B.get_or_init(|| Regex::new(r"(?is)<b>(.*?)</b>").unwrap());

    let alt_p1 = format!("{}の", players[0]);
    let alt_p2 = format!("{}の", players[1]);

    let mut blocks = Vec::new();
    for cap in re_p.captures_iter(seg_html) {
        let align = match cap[1].to_ascii_lowercase().as_str() {
            "left" => Some(0),
            "right" => Some(1),
            _ => None,
        };
        let inner = &cap[2];
        let alt_side = re_alt.captures(inner).and_then(|c| {
            let v = &c[1];
            if v == alt_p1 {
                Some(0)
            } else if v == alt_p2 {
                Some(1)
            } else {
                None
            }
        });

        let mut lines = Vec::new();
        for rl in re_br_nl.split(inner) {
            let no_img = re_img.replace_all(rl, "");
            let bolds: Vec<String> = re_b
                .captures_iter(&no_img)
                .map(|bc| strip_html_tags(&bc[1]).trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let text = strip_html_tags(&no_img).trim().to_string();
            let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
            if !text.is_empty() && !matches!(compact.as_str(), "戻る" | "データ／戻る" | "データ/戻る") {
                lines.push(ParsedLine { text, bolds });
            }
        }
        if !lines.is_empty() {
            blocks.push(ParsedBlock {
                align,
                alt_side,
                lines,
            });
        }
    }
    blocks
}

/// Match a switch / send-out line using exact player names (Trap 7 safe even when a
/// player name contains `は` or `の`). Returns `(side, out_species_opt, in_species)`.
fn match_switch_line<'a>(
    text: &'a str,
    players: &[String; 2],
    align: Option<usize>,
) -> Option<(usize, Option<&'a str>, &'a str)> {
    let order: [usize; 2] = match align {
        Some(1) => [1, 0],
        _ => [0, 1],
    };
    for s in order {
        let prefix = format!("{}は", players[s]);
        if let Some(rest) = text.strip_prefix(&prefix) {
            if let Some(body) = rest.strip_suffix("を繰り出した！") {
                if let Some((out_sp, in_sp)) = body.split_once("を戻して") {
                    if !out_sp.is_empty() && !in_sp.is_empty() {
                        return Some((s, Some(out_sp), in_sp));
                    }
                } else if !body.is_empty() {
                    return Some((s, None, body));
                }
            }
        }
    }
    None
}

fn find_roster_slot(roster: &[PreviewMonInfo], raw_species: &str) -> Option<usize> {
    let dict = jp_dict();
    if let Some(sp_id) = dict.lookup_species(raw_species) {
        if let Some(pos) = roster.iter().position(|m| m.species_id == sp_id) {
            return Some(pos);
        }
    }
    let norm = norm_jp_keep_gender(raw_species);
    roster.iter().position(|m| m.species_jp_norm == norm)
}

fn parse_stat_jp(raw: &str) -> Option<&'static str> {
    match norm_jp(raw).as_str() {
        "こうげき" | "攻撃" => Some("atk"),
        "ぼうぎょ" | "防御" => Some("def"),
        "とくこう" | "特攻" => Some("spa"),
        "とくぼう" | "特防" => Some("spd"),
        "すばやさ" | "素早さ" => Some("spe"),
        "めいちゅう" | "めいちゅうりつ" | "命中" | "命中率" => Some("accuracy"),
        "かいひ" | "かいひりつ" | "回避" | "回避率" => Some("evasion"),
        _ => None,
    }
}

fn parse_two_turn_charge_line(text: &str) -> Option<&'static str> {
    if text.contains("のまわりを空気がうずまく") {
        Some("razorwind")
    } else if text.contains("ひかりを吸収") {
        Some("solarbeam")
    } else if text.contains("空高く飛び上がった") || text.contains("そらたかく") {
        Some("fly")
    } else if text.contains("穴を掘った") || text.contains("あなをほった") || text.contains("地中に潜った") {
        Some("dig")
    } else if text.contains("首をひっこめた") || text.contains("くびをひっこめた") {
        Some("skullbash")
    } else if text.contains("激しい光に包まれた") || text.contains("激しい光が包む") || text.contains("ひかりにつつまれた") {
        Some("skyattack")
    } else {
        None
    }
}

fn is_bind_move_id(id: &str) -> bool {
    matches!(id, "bind" | "wrap" | "firespin" | "clamp" | "whirlpool")
}

fn parse_hp_change_line(text: &str) -> Option<(String, i32, i32)> {
    static RE_HP: OnceLock<Regex> = OnceLock::new();
    let re = RE_HP.get_or_init(|| Regex::new(r"^(.+?)の\s*(?:HP|ＨＰ)\s*(\d+)\s*→\s*(\d+)$").unwrap());
    let folded = fold_fullwidth_ascii(text);
    let c = re.captures(&folded)?;
    Some((
        c[1].trim().to_string(),
        c[2].parse::<i32>().ok()?,
        c[3].parse::<i32>().ok()?,
    ))
}

fn parse_perish_count(text: &str) -> Option<i32> {
    static RE_PERISH: OnceLock<Regex> = OnceLock::new();
    let re = RE_PERISH.get_or_init(|| Regex::new(r"ほろびのカウントが(\d+)になった").unwrap());
    let folded = fold_fullwidth_ascii(text);
    re.captures(&folded).and_then(|c| c[1].parse::<i32>().ok())
}

/// Transpile a Gym Leader's Castle `LLOG` HTML document into canonical PS protocol lines
/// consumable directly by `ProtocolAgent::push_line`.
pub fn transpile_llog(
    llog_html: &str,
    preview_override: Option<&ParsedPreview>,
    opts: &TranspileOptions,
) -> Result<TranspiledLlog, String> {
    static RE_HR: OnceLock<Regex> = OnceLock::new();
    let re_hr = RE_HR.get_or_init(|| Regex::new(r"(?i)<hr[^>]*>").unwrap());

    let (trimmed, has_win_banner) = trim_llog_body(llog_html);
    let mut parts: Vec<&str> = re_hr.split(&trimmed).collect();

    // Parse header from `LLOG` parts[0] when available, falling back to `preview_override`.
    let parsed_header = parts
        .first()
        .and_then(|hdr| parse_team_preview_html(hdr).ok());
    let preview = match (parsed_header, preview_override) {
        (Some(h), _) => h,
        (None, Some(ov)) => ov.clone(),
        (None, None) => return Err("LLOG missing parsable header and no preview override".to_string()),
    };

    let players = [preview.p1_name.clone(), preview.p2_name.clone()];
    let rosters = [preview.p1_mons.clone(), preview.p2_mons.clone()];
    let dict = jp_dict();

    // Drop trailing empty turn segments (e.g. a trailing `<hr>` before the next turn begins).
    while parts.len() > 2 && parse_turn_blocks(parts[parts.len() - 1], &players).is_empty() {
        parts.pop();
    }

    let mut lines = preview_protocol_lines(&preview);
    let mut active: [Option<usize>; 2] = [None, None];
    let mut appeared: [Vec<bool>; 2] = [
        vec![false; rosters[0].len()],
        vec![false; rosters[1].len()],
    ];
    let mut cur_hp: [Vec<Option<i32>>; 2] = [
        vec![None; rosters[0].len()],
        vec![None; rosters[1].len()],
    ];
    let mut max_hp: [Vec<Option<i32>>; 2] = [
        vec![None; rosters[0].len()],
        vec![None; rosters[1].len()],
    ];
    let mut fainted: [Vec<bool>; 2] = [
        vec![false; rosters[0].len()],
        vec![false; rosters[1].len()],
    ];
    let mut status_wire: [Vec<&'static str>; 2] = [
        vec![""; rosters[0].len()],
        vec![""; rosters[1].len()],
    ];
    let mut item_override: [Vec<Option<String>>; 2] = [
        vec![None; rosters[0].len()],
        vec![None; rosters[1].len()],
    ];
    let hp_bounds: [Vec<Option<(i32, i32)>>; 2] = std::array::from_fn(|s| {
        rosters[s]
            .iter()
            .map(|m| legal_hp_bounds(&m.species_id, m.level))
            .collect()
    });
    let mut unrecognized_lines: Vec<String> = Vec::new();

    // Seed exact max_hp from live top table when supplied.
    for s in 0..2 {
        for (&slot, &mhp) in &opts.known_max_hp[s] {
            if slot < max_hp[s].len() && mhp > 0 {
                max_hp[s][slot] = Some(mhp);
            }
        }
    }

    let format_switch_hp = |s: usize,
                            slot: usize,
                            cur_hp: &[Vec<Option<i32>>; 2],
                            max_hp: &[Vec<Option<i32>>; 2],
                            status_wire: &[Vec<&'static str>; 2]| {
        let st = status_wire[s][slot];
        match (cur_hp[s][slot], max_hp[s][slot]) {
            (Some(c), Some(m)) if m > 0 => format_hp_token(c, Some(m), st),
            (None, Some(m)) if m > 0 => format_hp_token(m, Some(m), st),
            (Some(c), None) => format_hp_token(c, None, st),
            _ => String::new(),
        }
    };

    // Turn 0: initial leads + switch-in Berserk Gene
    let mut has_turn_zero = false;
    if parts.len() >= 2 {
        let t0_blocks = parse_turn_blocks(parts[1], &players);
        for blk in &t0_blocks {
            let eff_side = blk.alt_side.or(blk.align);
            for ln in &blk.lines {
                let text = ln.text.as_str();
                if let Some((s_idx, _, in_sp)) = match_switch_line(text, &players, blk.align) {
                    if let Some(slot) = find_roster_slot(&rosters[s_idx], in_sp) {
                        has_turn_zero = true;
                        active[s_idx] = Some(slot);
                        appeared[s_idx][slot] = true;
                        let mon = &rosters[s_idx][slot];
                        let ident = format_ident(s_idx, mon);
                        let det = format_details(mon);
                        let hp_str =
                            format_switch_hp(s_idx, slot, &cur_hp, &max_hp, &status_wire);
                        lines.push(format!("|switch|{ident}|{det}|{hp_str}"));
                    }
                    continue;
                }
                if text.contains("はかいのいでんしがさどうした") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            item_override[s][slot] = Some(String::new());
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-enditem|{ident}|Berserk Gene"));
                        }
                    }
                    continue;
                }
                if let Some(s) = eff_side {
                    if let Some(slot) = active[s] {
                        let ident = format_ident(s, &rosters[s][slot]);
                        if emit_boost_or_confusion_line(text, &ln.bolds, &ident, &mut lines) {
                            continue;
                        }
                    }
                }
            }
        }
    }

    let n_turns = parts.len().saturating_sub(2);
    // Once leads are out (Turn 0 present or at least 1 turn exists), Turn 1 starts.
    if parts.len() >= 2 {
        lines.push("|turn|1".to_string());
    }

    for t_idx in 1..=n_turns {
        let seg = parts[t_idx + 1];
        let blocks = parse_turn_blocks(seg, &players);
        let is_last = t_idx == n_turns;

        let mut cur_actor: Option<usize> = None;
        let mut cur_move_id: Option<String> = None;
        let mut caller_move: Option<&'static str> = None;
        let mut pending_hyperbeam: Option<(usize, usize)> = None;
        let mut pending_confusion_self_hit: Option<usize> = None;
        let mut emitted_sleep_cant: [bool; 2] = [false, false];
        let mut saw_eot_phase = false;

        let flush_hyperbeam = |pending: &mut Option<(usize, usize)>,
                               active: &[Option<usize>; 2],
                               fainted: &[Vec<bool>; 2],
                               rosters: &[Vec<PreviewMonInfo>; 2],
                               lines: &mut Vec<String>| {
            if let Some((hs, hslot)) = pending.take() {
                if active[hs] == Some(hslot) && !fainted[hs][hslot] {
                    let ident = format_ident(hs, &rosters[hs][hslot]);
                    lines.push(format!("|-mustrecharge|{ident}"));
                }
            }
        };

        for (bi, blk) in blocks.iter().enumerate() {
            let eff_side = blk.alt_side.or(blk.align);
            let block_first = blk.lines.first().map(|l| l.text.as_str()).unwrap_or("");
            let is_leech_block = block_first.contains("たいりょくをうばう");
            let mut hp_idx_in_block = 0usize;
            let mut pain_split_seen = false;

            for (li, ln) in blk.lines.iter().enumerate() {
                let text = ln.text.as_str();
                let prev_text = if li > 0 {
                    blk.lines[li - 1].text.as_str()
                } else {
                    ""
                };

                // 1. Switch / send-out
                if let Some((s_idx, _, in_sp)) = match_switch_line(text, &players, blk.align) {
                    flush_hyperbeam(
                        &mut pending_hyperbeam,
                        &active,
                        &fainted,
                        &rosters,
                        &mut lines,
                    );
                    if let Some(prev_slot) = active[s_idx] {
                        if status_wire[s_idx][prev_slot] == "tox" {
                            status_wire[s_idx][prev_slot] = "psn";
                        }
                    }
                    emitted_sleep_cant[s_idx] = false;
                    if let Some(slot) = find_roster_slot(&rosters[s_idx], in_sp) {
                        cur_actor = Some(s_idx);
                        cur_move_id = None;
                        caller_move = None;
                        pending_confusion_self_hit = None;
                        active[s_idx] = Some(slot);
                        appeared[s_idx][slot] = true;
                        let mon = &rosters[s_idx][slot];
                        let ident = format_ident(s_idx, mon);
                        let det = format_details(mon);
                        let hp_str =
                            format_switch_hp(s_idx, slot, &cur_hp, &max_hp, &status_wire);
                        lines.push(format!("|switch|{ident}|{det}|{hp_str}"));
                        if hp_str.is_empty() && !status_wire[s_idx][slot].is_empty() {
                            lines.push(format!(
                                "|-status|{ident}|{}|[silent]",
                                status_wire[s_idx][slot]
                            ));
                        }
                    }
                    continue;
                }

                // 2. Roar / Whirlwind drag-in (Trap 6: uses actor's ALT, NOT target's!)
                if let Some(sp_raw) = text.strip_suffix("が戦闘にひきずりだされた！") {
                    let drag_side = cur_actor
                        .map(|a| 1 - a)
                        .or_else(|| eff_side.map(|s| 1 - s));
                    if let Some(ds) = drag_side {
                        if let Some(prev_slot) = active[ds] {
                            if status_wire[ds][prev_slot] == "tox" {
                                status_wire[ds][prev_slot] = "psn";
                            }
                        }
                        emitted_sleep_cant[ds] = false;
                        if let Some(slot) = find_roster_slot(&rosters[ds], sp_raw) {
                            active[ds] = Some(slot);
                            appeared[ds][slot] = true;
                            let mon = &rosters[ds][slot];
                            let ident = format_ident(ds, mon);
                            let det = format_details(mon);
                            let hp_str =
                                format_switch_hp(ds, slot, &cur_hp, &max_hp, &status_wire);
                            lines.push(format!("|drag|{ident}|{det}|{hp_str}"));
                            if hp_str.is_empty() && !status_wire[ds][slot].is_empty() {
                                lines.push(format!(
                                    "|-status|{ident}|{}|[silent]",
                                    status_wire[ds][slot]
                                ));
                            }
                        }
                    }
                    continue;
                }

                // 3. Berserk Gene on switch-in
                if text.contains("はかいのいでんしがさどうした") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            item_override[s][slot] = Some(String::new());
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-enditem|{ident}|Berserk Gene"));
                        }
                    }
                    continue;
                }

                // 4. Move declaration: `<B>Sp</B>の<B>Move</B>！`
                if let (Some(s), true) = (eff_side, text.ends_with('！') && ln.bolds.len() >= 2) {
                    let sp_raw = &ln.bolds[0];
                    let mv_raw = &ln.bolds[1];
                    let expected_decl = format!("{sp_raw}の{mv_raw}！");
                    if text == expected_decl {
                        pending_confusion_self_hit = None;
                        flush_hyperbeam(
                            &mut pending_hyperbeam,
                            &active,
                            &fainted,
                            &rosters,
                            &mut lines,
                        );
                        // Castle prints `<Sp>の<Move>！` followed immediately by `は封じられている！`
                        // when a Disabled move is attempted (Encore + Disable). Do not emit `|move|`
                        // or arm `pending_hyperbeam` for an aborted Disabled move.
                        if blk
                            .lines
                            .get(li + 1)
                            .is_some_and(|nx| nx.text.ends_with("は封じられている！"))
                        {
                            cur_actor = Some(s);
                            cur_move_id = None;
                            caller_move = None;
                            continue;
                        }
                        if let (Some(slot), Some(mut mv_id)) = (
                            find_roster_slot(&rosters[s], sp_raw),
                            dict.lookup_move(mv_raw).map(str::to_string),
                        ) {
                            // Trap 2: Sketch success prints `メロメロ！` followed by `をスケッチした！`
                            if mv_id == "attract" {
                                let mut has_sketch = blk.lines[li + 1..]
                                    .iter()
                                    .any(|x| x.text.contains("をスケッチした！"));
                                if !has_sketch {
                                    if let Some(next_blk) = blocks.get(bi + 1) {
                                        if next_blk.alt_side.or(next_blk.align) == Some(s) {
                                            has_sketch = next_blk
                                                .lines
                                                .iter()
                                                .take(2)
                                                .any(|x| x.text.contains("をスケッチした！"));
                                        }
                                    }
                                }
                                if has_sketch {
                                    mv_id = "sketch".to_string();
                                }
                            }

                            active[s] = Some(slot);
                            appeared[s][slot] = true;
                            let actor_ident = format_ident(s, &rosters[s][slot]);
                            let tgt_ident = if move_targets_self(&mv_id, &rosters[s][slot].species_id)
                            {
                                actor_ident.clone()
                            } else {
                                active[1 - s]
                                    .map(|ts| format_ident(1 - s, &rosters[1 - s][ts]))
                                    .unwrap_or_else(|| actor_ident.clone())
                            };
                            let mv_display = dict.move_display(&mv_id);

                            let from_caller = if cur_actor == Some(s) {
                                caller_move.take()
                            } else {
                                caller_move = None;
                                None
                            };

                            if let Some(caller) = from_caller {
                                lines.push(format!(
                                    "|move|{actor_ident}|{mv_display}|{tgt_ident}|[from] move: {caller}"
                                ));
                            } else {
                                lines.push(format!("|move|{actor_ident}|{mv_display}|{tgt_ident}"));
                            }

                            cur_actor = Some(s);
                            cur_move_id = Some(mv_id.clone());
                            if mv_id == "hyperbeam" {
                                pending_hyperbeam = Some((s, slot));
                            }

                            match mv_id.as_str() {
                                "sleeptalk" => caller_move = Some("Sleep Talk"),
                                "metronome" => caller_move = Some("Metronome"),
                                "mirrormove" => caller_move = Some("Mirror Move"),
                                _ => {}
                            }
                            continue;
                        }
                    }
                }

                // 4b. Two-turn charge lines (normal OR Metronome/Mirror Move without move header!)
                if let Some(charge_id) = parse_two_turn_charge_line(text) {
                    if let Some(s) = eff_side.or(cur_actor) {
                        if let Some(slot) = active[s] {
                            pending_confusion_self_hit = None;
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            let actor_ident = format_ident(s, &rosters[s][slot]);
                            let tgt_ident = active[1 - s]
                                .map(|ts| format_ident(1 - s, &rosters[1 - s][ts]))
                                .unwrap_or_else(|| actor_ident.clone());
                            let mv_display = dict.move_display(charge_id);
                            let from_caller = if cur_actor == Some(s) {
                                caller_move.take()
                            } else {
                                caller_move = None;
                                None
                            };
                            if let Some(caller) = from_caller {
                                lines.push(format!(
                                    "|move|{actor_ident}|{mv_display}|{tgt_ident}|[from] move: {caller}|[still]"
                                ));
                            } else if !(cur_actor == Some(s)
                                && cur_move_id.as_deref() == Some(charge_id))
                            {
                                lines.push(format!(
                                    "|move|{actor_ident}|{mv_display}|{tgt_ident}|[still]"
                                ));
                            }
                            lines.push(format!("|-prepare|{actor_ident}|{mv_display}"));
                            cur_actor = Some(s);
                            cur_move_id = Some(charge_id.to_string());
                        }
                    }
                    continue;
                }

                // 5. Critical hit / Effectiveness / OHKO / Miss / Fail / Protect block
                if text == "急所にあたった！" || text == "急所に当たった！" {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active[1 - a] {
                            let tgt = format_ident(1 - a, &rosters[1 - a][ts]);
                            lines.push(format!("|-crit|{tgt}"));
                        }
                    }
                    continue;
                }
                if text == "効果抜群だ！" || text.contains("こうかはばつぐん") {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active[1 - a] {
                            let tgt = format_ident(1 - a, &rosters[1 - a][ts]);
                            lines.push(format!("|-supereffective|{tgt}"));
                        }
                    }
                    continue;
                }
                if text.contains("効果はイマイチ") || text.contains("こうかはいまひとつ") {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active[1 - a] {
                            let tgt = format_ident(1 - a, &rosters[1 - a][ts]);
                            lines.push(format!("|-resisted|{tgt}"));
                        }
                    }
                    continue;
                }
                if text.ends_with("には効果がないようだ・・")
                    || text.ends_with("には効かないようだ・・")
                    || text.contains("こうかがないみたいだ")
                {
                    if cur_move_id.as_deref() == Some("hyperbeam") {
                        pending_hyperbeam = None;
                    }
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active[1 - a] {
                            let tgt = format_ident(1 - a, &rosters[1 - a][ts]);
                            lines.push(format!("|-immune|{tgt}"));
                        }
                    }
                    continue;
                }
                if text.contains("一撃必殺") {
                    lines.push("|-ohko|".to_string());
                    continue;
                }
                if text.contains("攻撃ははずれた") || text.contains("攻撃は外れた") {
                    if cur_move_id.as_deref() == Some("hyperbeam") {
                        pending_hyperbeam = None;
                    }
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(aslot) = active[a] {
                            let actor = format_ident(a, &rosters[a][aslot]);
                            let tgt = active[1 - a]
                                .map(|ts| format_ident(1 - a, &rosters[1 - a][ts]))
                                .unwrap_or_default();
                            lines.push(format!("|-miss|{actor}|{tgt}"));
                        }
                    }
                    continue;
                }
                if text.contains("しかし、うまくきまらなかった")
                    || text.contains("しかしＨＰがたりなかった")
                    || text.contains("しかし交換できるポケモンがいなかった")
                {
                    if cur_move_id.as_deref() == Some("hyperbeam") {
                        pending_hyperbeam = None;
                    }
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(aslot) = active[a] {
                            let actor = format_ident(a, &rosters[a][aslot]);
                            lines.push(format!("|-fail|{actor}"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はまもっている！") {
                    if cur_move_id.as_deref() == Some("hyperbeam") {
                        pending_hyperbeam = None;
                    }
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active[1 - a] {
                            let tgt = format_ident(1 - a, &rosters[1 - a][ts]);
                            lines.push(format!("|-activate|{tgt}|Protect"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はこらえている！") {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active[1 - a] {
                            let tgt = format_ident(1 - a, &rosters[1 - a][ts]);
                            lines.push(format!("|-activate|{tgt}|move: Endure"));
                        }
                    }
                    continue;
                }

                // 6. Cant-move lines (sleep, paralysis, freeze, flinch, recharge, attract, disable)
                if let Some(s) = eff_side {
                    if let Some(slot) = active[s] {
                        let ident = format_ident(s, &rosters[s][slot]);
                        if text.ends_with("はぐうぐう眠っている") {
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            if !emitted_sleep_cant[s] {
                                lines.push(format!("|cant|{ident}|slp"));
                                emitted_sleep_cant[s] = true;
                            }
                            continue;
                        }
                        if text.ends_with("は眠っていて動けない！") {
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            if !emitted_sleep_cant[s] {
                                lines.push(format!("|cant|{ident}|slp"));
                                emitted_sleep_cant[s] = true;
                            }
                            continue;
                        }
                        if text.ends_with("はからだが痺れて動けない！") {
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            lines.push(format!("|cant|{ident}|par"));
                            continue;
                        }
                        if text.ends_with("は凍っていて動けない！") {
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            lines.push(format!("|cant|{ident}|frz"));
                            continue;
                        }
                        if text.ends_with("はひるんだ！") {
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            lines.push(format!("|cant|{ident}|flinch"));
                            continue;
                        }
                        if text.ends_with("は反動で動けない！") {
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            lines.push(format!("|cant|{ident}|recharge"));
                            continue;
                        }
                        if text.ends_with("はメロメロで技がだせなかった！") {
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            lines.push(format!("|cant|{ident}|Attract"));
                            continue;
                        }
                        if text.ends_with("は封じられている！") {
                            flush_hyperbeam(
                                &mut pending_hyperbeam,
                                &active,
                                &fainted,
                                &rosters,
                                &mut lines,
                            );
                            lines.push(format!("|cant|{ident}|Disable"));
                            continue;
                        }
                        if text.ends_with("は混乱している") {
                            lines.push(format!("|-activate|{ident}|confusion"));
                            continue;
                        }
                        if text.ends_with("はわけもわからず自分を攻撃した！") {
                            // PS.cgi places the resulting `HP old→new` in the next `<P>` block,
                            // so arm `pending_confusion_self_hit` across block boundaries.
                            pending_confusion_self_hit = Some(s);
                            continue;
                        }
                        if text.ends_with("は正気に戻った！") {
                            lines.push(format!("|-end|{ident}|confusion"));
                            continue;
                        }
                        if text.ends_with("は目を覚ました！") {
                            status_wire[s][slot] = "";
                            lines.push(format!("|-curestatus|{ident}|slp"));
                            continue;
                        }
                        if text.ends_with("の氷がとけた！") {
                            if cur_move_id.as_deref().map_or(true, |m| {
                                !matches!(
                                    m,
                                    "flamethrower"
                                        | "fireblast"
                                        | "firepunch"
                                        | "ember"
                                        | "flamewheel"
                                        | "sacredfire"
                                )
                            }) {
                                saw_eot_phase = true;
                            }
                            status_wire[s][slot] = "";
                            lines.push(format!("|-curestatus|{ident}|frz"));
                            continue;
                        }
                    }
                }

                // 7. Mimic / Sketch / Transform / Typechange / Thief / Disable / Encore / Trap / Bind
                if let Some(s) = eff_side {
                    if let Some(slot) = active[s] {
                        let ident = format_ident(s, &rosters[s][slot]);
                        if text.contains("をスケッチした！") {
                            if let Some(mv_id) = extract_copied_move(text, &ln.bolds, "をスケッチした！") {
                                lines.push(format!(
                                    "|-activate|{ident}|move: Sketch|{}",
                                    dict.move_display(&mv_id)
                                ));
                            }
                            continue;
                        }
                        if text.contains("をコピーした！") || text.contains("を覚えた！") {
                            let suffix = if text.contains("をコピーした！") {
                                "をコピーした！"
                            } else {
                                "を覚えた！"
                            };
                            if let Some(mv_id) = extract_copied_move(text, &ln.bolds, suffix) {
                                lines.push(format!(
                                    "|-activate|{ident}|move: Mimic|{}",
                                    dict.move_display(&mv_id)
                                ));
                            }
                            continue;
                        }
                        if text.ends_with("にへんしんした！") {
                            if let Some(ts) = active[1 - s] {
                                let tgt = format_ident(1 - s, &rosters[1 - s][ts]);
                                lines.push(format!("|-transform|{ident}|{tgt}"));
                            }
                            continue;
                        }
                        if text.contains("タイプを自分に貼り付けた") {
                            if let Some(en_type) = extract_typechange_en(text, &ln.bolds) {
                                lines.push(format!("|-start|{ident}|typechange|{en_type}"));
                            } else {
                                lines.push(format!("|-start|{ident}|typechange"));
                            }
                            continue;
                        }
                        if text.ends_with("を奪った！") {
                            if let Some(item_id) = extract_thief_item(text) {
                                if let Some(ts) = active[1 - s] {
                                    item_override[s][slot] = Some(item_id.clone());
                                    item_override[1 - s][ts] = Some(String::new());
                                    let victim = format_ident(1 - s, &rosters[1 - s][ts]);
                                    lines.push(format!(
                                        "|-item|{ident}|{}|[from] move: Thief|[of] {victim}",
                                        dict.item_display(&item_id)
                                    ));
                                }
                            }
                            continue;
                        }
                        if text.ends_with("を封じた！") && ln.bolds.len() >= 3 {
                            if let (Some(ts), Some(mv_id)) =
                                (active[1 - s], dict.lookup_move(&ln.bolds[2]))
                            {
                                let tgt = format_ident(1 - s, &rosters[1 - s][ts]);
                                lines.push(format!(
                                    "|-start|{tgt}|Disable|{}",
                                    dict.move_display(mv_id)
                                ));
                            }
                            continue;
                        }
                        if text.contains("かなしばりがとけた") || text.contains("封じられていた") {
                            lines.push(format!("|-end|{ident}|Disable"));
                            continue;
                        }
                    }
                }

                // Trap 6: Encore target has attacker's ALT!
                if text.ends_with("はアンコールをうけた！") {
                    let tgt_side = cur_actor.map(|a| 1 - a).or_else(|| eff_side.map(|s| 1 - s));
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active[ts_side] {
                            let tgt = format_ident(ts_side, &rosters[ts_side][ts]);
                            lines.push(format!("|-start|{tgt}|Encore"));
                        }
                    }
                    continue;
                }
                if text.ends_with("のアンコール状態がとけた。") || text.ends_with("のアンコール状態がとけた") {
                    saw_eot_phase = true;
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-end|{ident}|Encore"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はもうにげられない！") {
                    let tgt_side = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active[ts_side] {
                            let tgt = format_ident(ts_side, &rosters[ts_side][ts]);
                            lines.push(format!("|-activate|{tgt}|trapped"));
                        }
                    }
                    continue;
                }
                if text.ends_with("の攻撃から解放された！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            let side_tag = if s == 0 { "p1" } else { "p2" };
                            // Rapid Spin clears Spikes, Leech Seed, and partiallytrapped.
                            lines.push(format!("|-sideend|{side_tag}|Spikes"));
                            lines.push(format!("|-end|{ident}|Leech Seed"));
                            lines.push(format!("|-end|{ident}|Bind"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はメロメロになった！") {
                    let tgt_side = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active[ts_side] {
                            let tgt = format_ident(ts_side, &rosters[ts_side][ts]);
                            lines.push(format!("|-start|{tgt}|Attract"));
                        }
                    }
                    continue;
                }
                if text.contains("にメロメロだ！") {
                    continue;
                }

                // 8. Substitute / Protect / Endure / Destiny Bond / Focus Energy / Leech Seed / Curse / Nightmare / Perish Song / Belly Drum / Pain Split / Haze
                if text.contains("分身をつくりだした！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-start|{ident}|Substitute"));
                        }
                    }
                    continue;
                }
                if text.contains("にかわって分身が攻撃を受けた！") {
                    let opp_s = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(os) = opp_s {
                        if let Some(slot) = active[os] {
                            let ident = format_ident(os, &rosters[os][slot]);
                            lines.push(format!("|-activate|{ident}|Substitute|[damage]"));
                        }
                    }
                    continue;
                }
                if text.contains("分身はきえてしまった") {
                    let opp_s = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(os) = opp_s {
                        if let Some(slot) = active[os] {
                            let ident = format_ident(os, &rosters[os][slot]);
                            lines.push(format!("|-end|{ident}|Substitute"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はまもりの体勢にはいった！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-singleturn|{ident}|Protect"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はこらえる体勢にはいった！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-singleturn|{ident}|Endure"));
                        }
                    }
                    continue;
                }
                if text.ends_with("は相手をみちづれにしようとしている。") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-singlemove|{ident}|Destiny Bond"));
                        }
                    }
                    continue;
                }
                if text.ends_with("をみちづれにした！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-activate|{ident}|move: Destiny Bond"));
                        }
                        if let Some(ts) = active[1 - s] {
                            cur_hp[1 - s][ts] = Some(0);
                        }
                    }
                    continue;
                }
                if text.ends_with("ははりきっている！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-start|{ident}|move: Focus Energy"));
                        }
                    }
                    continue;
                }
                if text.ends_with("にたねをうえつけた！") {
                    let tgt_side = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active[ts_side] {
                            let tgt = format_ident(ts_side, &rosters[ts_side][ts]);
                            lines.push(format!("|-start|{tgt}|move: Leech Seed"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はたいりょくを削って相手にのろいをかけた！") {
                    if let Some(s) = eff_side {
                        if let Some(ts) = active[1 - s] {
                            let tgt = format_ident(1 - s, &rosters[1 - s][ts]);
                            lines.push(format!("|-start|{tgt}|Curse"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はあくむをみはじめた！") {
                    let tgt_side = cur_actor.map(|a| 1 - a).or_else(|| eff_side.map(|s| 1 - s));
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active[ts_side] {
                            let tgt = format_ident(ts_side, &rosters[ts_side][ts]);
                            lines.push(format!("|-start|{tgt}|Nightmare"));
                        }
                    }
                    continue;
                }
                if text.contains("おたがいのポケモンは") && text.contains("ターン後にほろんでしまう") {
                    for s in 0..2 {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-start|{ident}|perish3"));
                        }
                    }
                    continue;
                }
                if let Some(cnt) = parse_perish_count(text) {
                    saw_eot_phase = true;
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-start|{ident}|perish{cnt}"));
                        }
                    }
                    continue;
                }
                if text.ends_with("はたいりょくを削ってこうげきを最大まであげた！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active[s] {
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|-boost|{ident}|atk|12"));
                        }
                    }
                    continue;
                }
                if text.contains("おたがいの体力をわかちあった") {
                    pain_split_seen = true;
                    continue;
                }
                if text == "すべての能力が元に戻った！" {
                    lines.push("|-clearallboost|".to_string());
                    continue;
                }

                // 9. Side conditions (Spikes / Reflect / Light Screen / Safeguard / Mist)
                if text.ends_with("はまきびしをまいた！") {
                    if let Some(s) = eff_side {
                        let foe_tag = if s == 0 { "p2" } else { "p1" };
                        lines.push(format!("|-sidestart|{foe_tag}|move: Spikes"));
                    }
                    continue;
                }
                if text.ends_with("は物理攻撃に強くなった。") {
                    if let Some(s) = eff_side {
                        let tag = if s == 0 { "p1" } else { "p2" };
                        lines.push(format!("|-sidestart|{tag}|Reflect"));
                    }
                    continue;
                }
                if text.ends_with("は特殊攻撃に強くなった。") {
                    if let Some(s) = eff_side {
                        let tag = if s == 0 { "p1" } else { "p2" };
                        lines.push(format!("|-sidestart|{tag}|Light Screen"));
                    }
                    continue;
                }
                if text.contains("神秘のベールに包まれた") || text.contains("しんぴのまもりに包まれた") {
                    if let Some(s) = eff_side {
                        let tag = if s == 0 { "p1" } else { "p2" };
                        lines.push(format!("|-sidestart|{tag}|Safeguard"));
                    }
                    continue;
                }
                if text.contains("白い霧に包まれた") || text.contains("しろいきりに包まれた") {
                    if let Some(s) = eff_side {
                        let tag = if s == 0 { "p1" } else { "p2" };
                        lines.push(format!("|-sidestart|{tag}|Mist"));
                    }
                    continue;
                }
                if text.contains("の効果がきれた") || text.contains("の効果がなくなった") {
                    saw_eot_phase = true;
                    if let Some(s) = eff_side {
                        let tag = if s == 0 { "p1" } else { "p2" };
                        let cond = if text.contains("リフレクター") {
                            Some("Reflect")
                        } else if text.contains("ひかりのかべ") {
                            Some("Light Screen")
                        } else if text.contains("しんぴのまもり") {
                            Some("Safeguard")
                        } else if text.contains("しろいきり") {
                            Some("Mist")
                        } else {
                            None
                        };
                        if let Some(c) = cond {
                            lines.push(format!("|-sideend|{tag}|{c}"));
                        }
                    }
                    continue;
                }

                // 10. Weather (Trap 4: ALIGN="center")
                if text.contains("すなあらしがふきはじめた") {
                    lines.push("|-weather|Sandstorm".to_string());
                    continue;
                }
                if text.contains("すなあらしがふきあれる") {
                    saw_eot_phase = true;
                    lines.push("|-weather|Sandstorm|[upkeep]".to_string());
                    continue;
                }
                if text.contains("すなあらしがおさまった") || text.contains("砂嵐はおさまった") {
                    saw_eot_phase = true;
                    lines.push("|-weather|none".to_string());
                    continue;
                }
                if text.contains("大雨になった") {
                    lines.push("|-weather|RainDance".to_string());
                    continue;
                }
                if text.contains("雨が降り続いている") {
                    saw_eot_phase = true;
                    lines.push("|-weather|RainDance|[upkeep]".to_string());
                    continue;
                }
                if text.contains("雨が降り止んだ") {
                    saw_eot_phase = true;
                    lines.push("|-weather|none".to_string());
                    continue;
                }
                if text.contains("日差しが強くなった") {
                    lines.push("|-weather|SunnyDay".to_string());
                    continue;
                }
                if text.contains("日差しが強い") {
                    saw_eot_phase = true;
                    lines.push("|-weather|SunnyDay|[upkeep]".to_string());
                    continue;
                }
                if text.contains("日差しが弱まった") {
                    saw_eot_phase = true;
                    lines.push("|-weather|none".to_string());
                    continue;
                }

                // 11. Major Status infliction & Heal Bell
                if text.contains("味方のすべての状態異常が回復した")
                    || text.contains("状態異常が治った")
                    || text.contains("すずの音色が響き渡った")
                {
                    let bell_side = cur_actor.or(eff_side);
                    if let Some(bs) = bell_side {
                        for st in &mut status_wire[bs] {
                            *st = "";
                        }
                        let ident = active[bs]
                            .map(|slot| format_ident(bs, &rosters[bs][slot]))
                            .unwrap_or_else(|| {
                                if bs == 0 {
                                    "p1: P1".to_string()
                                } else {
                                    "p2: P2".to_string()
                                }
                            });
                        lines.push(format!("|-cureteam|{ident}|[from] move: Heal Bell"));
                    }
                    continue;
                }
                if let Some(s) = eff_side {
                    if let Some(slot) = active[s] {
                        let ident = format_ident(s, &rosters[s][slot]);
                        if text.ends_with("は眠りはじめた！") {
                            status_wire[s][slot] = "slp";
                            lines.push(format!("|-status|{ident}|slp|[from] move: Rest"));
                            continue;
                        }
                        if text.ends_with("は眠ってしまった！") {
                            status_wire[s][slot] = "slp";
                            lines.push(format!("|-status|{ident}|slp"));
                            continue;
                        }
                        if text.ends_with("は猛毒におかされた！") || text.ends_with("は猛毒をあびた！") {
                            status_wire[s][slot] = "tox";
                            lines.push(format!("|-status|{ident}|tox"));
                            continue;
                        }
                        if text.ends_with("は毒におかされた！")
                            || text.ends_with("は毒をあびた！")
                            || text.ends_with("はどくをあびた！")
                            || text.ends_with("は毒をうけた！")
                        {
                            status_wire[s][slot] = "psn";
                            lines.push(format!("|-status|{ident}|psn"));
                            continue;
                        }
                        if text.ends_with("は火傷をおった！") {
                            status_wire[s][slot] = "brn";
                            lines.push(format!("|-status|{ident}|brn"));
                            continue;
                        }
                        if text.ends_with("は麻痺した！") {
                            status_wire[s][slot] = "par";
                            lines.push(format!("|-status|{ident}|par"));
                            continue;
                        }
                        if text.ends_with("はこおりづけになった！") {
                            status_wire[s][slot] = "frz";
                            lines.push(format!("|-status|{ident}|frz"));
                            continue;
                        }
                    }
                }

                // 12. Leftovers & Berry consumption
                if text.contains("たべのこしでＨＰを回復") || text.contains("たべのこしでHPを回復") {
                    saw_eot_phase = true;
                    continue; // Emitted with exact HP on the immediately following HP line
                }
                if let Some(s) = eff_side {
                    if let Some(slot) = active[s] {
                        let ident = format_ident(s, &rosters[s][slot]);
                        if let Some((berry_id, cure_kind)) = parse_berry_line(text, &ln.bolds) {
                            item_override[s][slot] = Some(String::new());
                            let item_name = dict.item_display(&berry_id);
                            lines.push(format!("|-enditem|{ident}|{item_name}"));
                            match cure_kind {
                                BerryCure::Confusion => {
                                    lines.push(format!("|-end|{ident}|confusion"));
                                }
                                BerryCure::Status(st) => {
                                    status_wire[s][slot] = "";
                                    lines.push(format!("|-curestatus|{ident}|{st}"));
                                }
                                BerryCure::Hp => {}
                                BerryCure::Pp => {
                                    let mv_opt = extract_mystery_berry_move(text, &ln.bolds)
                                        .or_else(|| {
                                            (cur_actor == Some(s))
                                                .then(|| cur_move_id.clone())
                                                .flatten()
                                        });
                                    if let Some(mv_id) = mv_opt {
                                        lines.push(format!(
                                            "|-activate|{ident}|item: Mystery Berry|{}",
                                            dict.move_display(&mv_id)
                                        ));
                                    }
                                }
                            }
                            continue;
                        }
                    }
                }

                // 13. Boosts / Unboosts / Confusion start
                if let Some(s) = eff_side {
                    if let Some(slot) = active[s] {
                        let ident = format_ident(s, &rosters[s][slot]);
                        if emit_boost_or_confusion_line(text, &ln.bolds, &ident, &mut lines) {
                            continue;
                        }
                        if text.ends_with("はもうあがらない") || text.ends_with("はもうさがらない") {
                            continue;
                        }
                    }
                }

                // 14. Faint line
                if let Some(sp_raw) = text.strip_suffix("は倒れた。。") {
                    if let Some(s) = eff_side {
                        let slot = find_roster_slot(&rosters[s], sp_raw).or(active[s]);
                        if let Some(slot) = slot {
                            if pending_hyperbeam == Some((s, slot)) {
                                pending_hyperbeam = None;
                            }
                            fainted[s][slot] = true;
                            cur_hp[s][slot] = Some(0);
                            status_wire[s][slot] = "";
                            let ident = format_ident(s, &rosters[s][slot]);
                            lines.push(format!("|faint|{ident}"));
                        }
                    }
                    continue;
                }

                // 15. HP Change line: `<Sp>の HP A→ B`
                if let Some((hp_sp_raw, old_hp, new_hp)) = parse_hp_change_line(text) {
                    // Trap 3: Present heal line has reversed arrow (new -> old) AND attacker's ALT!
                    if cur_move_id.as_deref() == Some("present")
                        && cur_actor.is_some()
                        && li > 0
                        && block_first.contains("プレゼント")
                    {
                        let tgt_side = 1 - cur_actor.unwrap();
                        if let Some(slot) = find_roster_slot(&rosters[tgt_side], &hp_sp_raw)
                            .or(active[tgt_side])
                        {
                            let (real_old, real_new) = (new_hp, old_hp);
                            let first_hp = cur_hp[tgt_side][slot].is_none();
                            let mhp = maybe_confirm_max_hp(
                                &mut max_hp[tgt_side][slot],
                                first_hp,
                                has_turn_zero,
                                real_old,
                                real_new,
                                false,
                                hp_bounds[tgt_side][slot],
                            );
                            cur_hp[tgt_side][slot] = Some(real_new);
                            let ident = format_ident(tgt_side, &rosters[tgt_side][slot]);
                            let hp_token = format_hp_token(
                                real_new,
                                mhp,
                                status_wire[tgt_side][slot],
                            );
                            lines.push(format!("|-heal|{ident}|{hp_token}"));
                        }
                        hp_idx_in_block += 1;
                        continue;
                    }

                    // Resolve owning side (Pain Split & Leech Seed share one <P> block for both sides!)
                    let mut hp_side = if pain_split_seen {
                        cur_actor.map(|a| if hp_idx_in_block == 0 { a } else { 1 - a })
                    } else if is_leech_block {
                        eff_side.map(|s| if hp_idx_in_block == 0 { s } else { 1 - s })
                    } else {
                        eff_side
                    };
                    if let Some(s) = hp_side {
                        let active_matches = active[s]
                            .and_then(|sl| {
                                dict.lookup_species(&hp_sp_raw)
                                    .map(|id| rosters[s][sl].species_id == id)
                            })
                            .unwrap_or(false);
                        if !active_matches {
                            let other = 1 - s;
                            let other_matches = active[other]
                                .and_then(|sl| {
                                    dict.lookup_species(&hp_sp_raw)
                                        .map(|id| rosters[other][sl].species_id == id)
                                })
                                .unwrap_or(false);
                            if other_matches {
                                hp_side = Some(other);
                            }
                        }
                    }

                    if let Some(s) = hp_side {
                        if let Some(slot) =
                            find_roster_slot(&rosters[s], &hp_sp_raw).or(active[s])
                        {
                            let sp_id = rosters[s][slot].species_id.clone();
                            let mut will_faint =
                                hp_change_faints_immediately(&blocks, bi, li, s, &sp_id, dict);
                            // Trap 1 final-turn Selfdestruct/Explosion double-KO exception:
                            // PS.cgi prints target HP X->0, exploder は倒れた。。, then WIN!
                            // (omitting target's は倒れた。。). Preserve the terminal KO.
                            let is_final_boom_ko = new_hp == 0
                                && !will_faint
                                && is_last
                                && has_win_banner
                                && matches!(
                                    cur_move_id.as_deref(),
                                    Some("selfdestruct" | "explosion")
                                )
                                && cur_actor == Some(1 - s)
                                && !side_has_later_activity(&blocks, bi, li, s);
                            if is_final_boom_ko {
                                will_faint = true;
                            }
                            // Trap 1: HP X -> 0 without `倒れた。。` = Focus Band / False Swipe 1 HP survival!
                            let effective_new = if new_hp == 0 && !will_faint {
                                1
                            } else {
                                new_hp
                            };
                            let is_rest_heal = effective_new > old_hp
                                && (prev_text.contains("眠りはじめた")
                                    || cur_move_id.as_deref() == Some("rest"));
                            let first_hp = cur_hp[s][slot].is_none();
                            let mhp = maybe_confirm_max_hp(
                                &mut max_hp[s][slot],
                                first_hp,
                                has_turn_zero,
                                old_hp,
                                effective_new,
                                is_rest_heal,
                                hp_bounds[s][slot],
                            );
                            cur_hp[s][slot] = Some(effective_new);
                            let ident = format_ident(s, &rosters[s][slot]);
                            let hp_token = format_hp_token(
                                effective_new,
                                mhp,
                                status_wire[s][slot],
                            );

                            if pain_split_seen {
                                lines.push(format!(
                                    "|-sethp|{ident}|{hp_token}|[from] move: Pain Split"
                                ));
                            } else if effective_new > old_hp {
                                let from_tag = if prev_text.contains("たべのこし") {
                                    "|[from] item: Leftovers"
                                } else if prev_text.contains("おうごんのみ") {
                                    "|[from] item: Gold Berry"
                                } else if prev_text.contains("きのみジュース") {
                                    "|[from] item: Berry Juice"
                                } else if prev_text.contains("きのみで") {
                                    "|[from] item: Berry"
                                } else if is_leech_block {
                                    "|[from] drain"
                                } else if is_rest_heal {
                                    "|[from] move: Rest"
                                } else {
                                    ""
                                };
                                lines.push(format!("|-heal|{ident}|{hp_token}{from_tag}"));
                            } else {
                                let is_conf_hit = pending_confusion_self_hit == Some(s)
                                    || prev_text.contains("わけもわからず自分を攻撃した");
                                if pending_confusion_self_hit == Some(s) {
                                    pending_confusion_self_hit = None;
                                }
                                let from_tag = if prev_text.contains("毒のダメージ") {
                                    "|[from] psn"
                                } else if prev_text.contains("火傷のダメージ") {
                                    "|[from] brn"
                                } else if is_conf_hit {
                                    "|[from] confusion"
                                } else if prev_text.contains("まきびしのダメージ") {
                                    "|[from] Spikes"
                                } else if prev_text.contains("すなあらしのダメージ") {
                                    saw_eot_phase = true;
                                    "|[from] Sandstorm"
                                } else if prev_text.contains("はのろわれている") {
                                    "|[from] Curse"
                                } else if prev_text.contains("はあくむにうなされている") {
                                    "|[from] Nightmare"
                                } else if is_leech_block {
                                    "|[from] Leech Seed"
                                } else if prev_text.contains("攻撃の反動をうけた") {
                                    "|[from] Recoil"
                                } else if prev_text.contains("いきおいあまって") {
                                    "|[from] highjumpkick"
                                } else if prev_text.contains("分身をつくりだした") {
                                    "|[from] move: Substitute"
                                } else if prev_text.contains("たいりょくを削ってこうげきを最大まであげた") {
                                    "|[from] move: Belly Drum"
                                } else if prev_text.contains("たいりょくを削って相手にのろいをかけた") {
                                    "|[from] Curse"
                                } else if is_bind_damage_cue(prev_text) {
                                    "|[from] move: Bind|[partiallytrapped]"
                                } else {
                                    ""
                                };
                                lines.push(format!("|-damage|{ident}|{hp_token}{from_tag}"));
                                if is_final_boom_ko {
                                    fainted[s][slot] = true;
                                    status_wire[s][slot] = "";
                                    lines.push(format!("|faint|{ident}"));
                                }
                            }
                        }
                    }
                    hp_idx_in_block += 1;
                    continue;
                }

                // 16. Bind / residual narration lines whose effect is carried by the next HP line
                if is_harmless_narration(text) {
                    if let (Some(a), Some(mv)) = (cur_actor, cur_move_id.as_deref()) {
                        if is_bind_move_id(mv) && is_bind_damage_cue(text) {
                            if let (Some(aslot), Some(tslot)) = (active[a], active[1 - a]) {
                                let actor = format_ident(a, &rosters[a][aslot]);
                                let tgt = format_ident(1 - a, &rosters[1 - a][tslot]);
                                lines.push(format!(
                                    "|-activate|{tgt}|move: {}|[of] {actor}",
                                    dict.move_display(mv)
                                ));
                            }
                        }
                    }
                    continue;
                }

                // Any remaining unknown line is recorded for diagnostics / tests.
                unrecognized_lines.push(text.to_string());
            }
        }

        flush_hyperbeam(
            &mut pending_hyperbeam,
            &active,
            &fainted,
            &rosters,
            &mut lines,
        );

        // End of turn segment `t_idx`:
        // Emit `|upkeep|` + `|turn|{t_idx + 1}` if another segment follows, OR if this is
        // the last segment and we are now entering the next move turn (`emit_next_turn_on_tail`).
        if !is_last || opts.emit_next_turn_on_tail {
            lines.push("|upkeep".to_string());
            lines.push(format!("|turn|{}", t_idx + 1));
        } else if saw_eot_phase {
            // Forced switch after EOT damage (Sandstorm / Perish Song): mark upkeep already ran.
            lines.push("|upkeep".to_string());
        }
    }

    let last_hp = std::array::from_fn(|s| {
        (0..rosters[s].len())
            .map(|slot| match (cur_hp[s][slot], max_hp[s][slot]) {
                (Some(c), Some(m)) => Some((c, m)),
                (None, Some(m)) => Some((m, m)),
                _ => None,
            })
            .collect()
    });

    Ok(TranspiledLlog {
        players,
        rosters,
        lines,
        turns_seen: n_turns as u16,
        active_slot: active,
        appeared,
        last_hp,
        last_cur_hp: cur_hp,
        fainted,
        item_override,
        unrecognized_lines,
    })
}

fn move_targets_self(mv_id: &str, actor_species_id: &str) -> bool {
    let raw = raw_dex_json();
    if mv_id == "curse" {
        let is_ghost = raw
            .get("species")
            .and_then(|m| m.get(actor_species_id))
            .and_then(|s| s.get("types"))
            .and_then(|t| t.as_array())
            .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("Ghost")));
        return !is_ghost;
    }
    let target = raw
        .get("moves")
        .and_then(|m| m.get(mv_id))
        .and_then(|e| e.get("target"))
        .and_then(|v| v.as_str())
        .unwrap_or("normal");
    matches!(
        target,
        "self" | "all" | "allySide" | "allyTeam" | "adjacentAllyOrSelf"
    )
}

fn legal_hp_bounds(species_id: &str, level: u8) -> Option<(i32, i32)> {
    let base_hp = raw_dex_json()
        .get("species")
        .and_then(|m| m.get(species_id))
        .and_then(|s| s.get("baseStats"))
        .and_then(|b| b.get("hp"))
        .and_then(|v| v.as_i64())? as i32;
    let lv = level.max(1) as i32;
    let lo = ((base_hp * 2) * lv) / 100 + lv + 10;
    let hi = (((base_hp + 15) * 2 + 63) * lv) / 100 + lv + 10;
    Some((lo, hi))
}

fn format_hp_token(cur: i32, max_hp: Option<i32>, status: &str) -> String {
    if cur <= 0 {
        return match max_hp {
            Some(m) if m > 0 => format!("0/{m} fnt"),
            _ => "0 fnt".to_string(),
        };
    }
    let st_suffix = if status.is_empty() {
        String::new()
    } else {
        format!(" {status}")
    };
    match max_hp {
        Some(m) if m > 0 => format!("{cur}/{m}{st_suffix}"),
        _ => format!("{cur}/?{st_suffix}"),
    }
}

fn maybe_confirm_max_hp(
    slot_max: &mut Option<i32>,
    first_hp_event: bool,
    has_turn_zero: bool,
    old_hp: i32,
    new_hp: i32,
    is_rest_heal: bool,
    bounds: Option<(i32, i32)>,
) -> Option<i32> {
    let in_bounds = |v: i32| v > 0 && bounds.map_or(true, |(lo, hi)| v >= lo && v <= hi);
    if let Some(prev) = *slot_max {
        if new_hp > prev && in_bounds(new_hp) {
            *slot_max = Some(new_hp);
            return Some(new_hp);
        }
        return Some(prev);
    }
    if first_hp_event && has_turn_zero && old_hp >= new_hp && in_bounds(old_hp) {
        *slot_max = Some(old_hp);
        return Some(old_hp);
    }
    if is_rest_heal && in_bounds(new_hp) {
        *slot_max = Some(new_hp);
        return Some(new_hp);
    }
    None
}

fn hp_change_faints_immediately(
    blocks: &[ParsedBlock],
    bi: usize,
    li: usize,
    side: usize,
    sp_id: &str,
    dict: &JpDict,
) -> bool {
    for (b_idx, blk) in blocks.iter().enumerate().skip(bi) {
        let s_hint = blk.alt_side.or(blk.align);
        let start_l = if b_idx == bi { li + 1 } else { 0 };
        for ln in blk.lines.iter().skip(start_l) {
            let text = ln.text.as_str();
            if let Some(sp_raw) = text.strip_suffix("は倒れた。。") {
                if s_hint == Some(side) && dict.lookup_species(sp_raw) == Some(sp_id) {
                    return true;
                }
                continue;
            }
            // Another HP change for this same mon proves it survived the earlier `-> 0` (Focus Band).
            if let Some((hp_sp_raw, _, _)) = parse_hp_change_line(text) {
                if s_hint == Some(side) && dict.lookup_species(&hp_sp_raw) == Some(sp_id) {
                    return false;
                }
            }
            // A subsequent move declaration starts a new action after Focus Band survival.
            if text.ends_with('！')
                && ln.bolds.len() >= 2
                && text == format!("{}の{}！", ln.bolds[0], ln.bolds[1])
            {
                return false;
            }
        }
    }
    false
}

fn extract_typechange_en(text: &str, bolds: &[String]) -> Option<&'static str> {
    let map_type = |raw: &str| -> Option<&'static str> {
        let t = raw.trim().trim_end_matches("タイプ");
        match t {
            "ノーマル" => Some("Normal"),
            "ほのお" | "炎" => Some("Fire"),
            "みず" | "水" => Some("Water"),
            "でんき" | "電気" => Some("Electric"),
            "くさ" | "草" => Some("Grass"),
            "こおり" | "氷" => Some("Ice"),
            "かくとう" | "格闘" => Some("Fighting"),
            "どく" | "毒" => Some("Poison"),
            "じめん" | "地面" => Some("Ground"),
            "ひこう" | "飛行" => Some("Flying"),
            "エスパー" => Some("Psychic"),
            "むし" | "虫" => Some("Bug"),
            "いわ" | "岩" => Some("Rock"),
            "ゴースト" => Some("Ghost"),
            "ドラゴン" => Some("Dragon"),
            "あく" | "悪" => Some("Dark"),
            "はがね" | "鋼" => Some("Steel"),
            _ => None,
        }
    };
    for b in bolds.iter().rev() {
        if let Some(en) = map_type(b) {
            return Some(en);
        }
    }
    let before = text.split("タイプを自分に貼り付けた").next()?;
    let after_ha = before.rsplit_once('は').map(|(_, r)| r).unwrap_or(before);
    map_type(after_ha)
}

fn extract_mystery_berry_move(text: &str, bolds: &[String]) -> Option<String> {
    let dict = jp_dict();
    for b in bolds.iter().rev() {
        if let Some(mid) = dict.lookup_move(b) {
            return Some(mid.to_string());
        }
    }
    let before_pp = text
        .split("のＰＰを回復")
        .next()
        .filter(|s| s.len() < text.len())
        .or_else(|| {
            text.split("のPPを回復")
                .next()
                .filter(|s| s.len() < text.len())
        })?;
    let mv_part = before_pp.rsplit_once('で').map(|(_, r)| r).unwrap_or(before_pp);
    dict.lookup_move(mv_part).map(str::to_string)
}

fn side_has_later_activity(blocks: &[ParsedBlock], bi: usize, li: usize, side: usize) -> bool {
    for (b_idx, blk) in blocks.iter().enumerate().skip(bi) {
        let s_hint = blk.alt_side.or(blk.align);
        let start_l = if b_idx == bi { li + 1 } else { 0 };
        for ln in blk.lines.iter().skip(start_l) {
            if s_hint == Some(side) && !ln.text.trim().is_empty() {
                return true;
            }
        }
    }
    false
}

fn emit_boost_or_confusion_line(
    text: &str,
    bolds: &[String],
    ident: &str,
    lines: &mut Vec<String>,
) -> bool {
    if text.ends_with("は混乱した！") {
        lines.push(format!("|-start|{ident}|confusion"));
        return true;
    }
    let (cmd, delta) = if text.contains("ぐ〜んとあがった")
        || text.contains("ぐ～んとあがった")
        || text.contains("ぐーんとあがった")
    {
        ("-boost", 2)
    } else if text.contains("があがった") {
        ("-boost", 1)
    } else if text.contains("がくっとさがった")
        || text.contains("がく〜んとさがった")
        || text.contains("がく～んとさがった")
    {
        ("-unboost", 2)
    } else if text.contains("がさがった") {
        ("-unboost", 1)
    } else {
        return false;
    };
    let stat = bolds
        .iter()
        .find_map(|b| parse_stat_jp(b))
        .or_else(|| {
            for (jp, st) in [
                ("こうげき", "atk"),
                ("ぼうぎょ", "def"),
                ("とくこう", "spa"),
                ("とくぼう", "spd"),
                ("すばやさ", "spe"),
                ("めいちゅう", "accuracy"),
                ("かいひ", "evasion"),
            ] {
                if text.contains(jp) {
                    return Some(st);
                }
            }
            None
        });
    if let Some(st) = stat {
        lines.push(format!("|{cmd}|{ident}|{st}|{delta}"));
        return true;
    }
    false
}

enum BerryCure {
    Confusion,
    Status(&'static str),
    Hp,
    Pp,
}

fn parse_berry_line(text: &str, bolds: &[String]) -> Option<(String, BerryCure)> {
    let cure = if text.contains("でこんらんを回復") {
        BerryCure::Confusion
    } else if text.contains("でめをさました") {
        BerryCure::Status("slp")
    } else if text.contains("でまひをなおした") {
        BerryCure::Status("par")
    } else if text.contains("でどくをなおした") {
        BerryCure::Status("psn")
    } else if text.contains("でやけどをなおした") {
        BerryCure::Status("brn")
    } else if text.contains("でこおりをとかした") {
        BerryCure::Status("frz")
    } else if text.contains("でＨＰを回復") || text.contains("でHPを回復") {
        BerryCure::Hp
    } else if text.contains("でＰＰを回復") || text.contains("でPPを回復") {
        BerryCure::Pp
    } else {
        return None;
    };
    let dict = jp_dict();
    // Try bold tokens first (Castle prints `<B>Sp</B>は<B>Item</B>で...`).
    for b in bolds {
        if let Some(id) = dict.lookup_item(b) {
            return Some((id.to_string(), cure));
        }
    }
    // Fallback substring scan for known Castle berries
    for (jp, id) in [
        ("きせきのみ", "miracleberry"),
        ("はっかのみ", "mintberry"),
        ("まひなおしのみ", "przcureberry"),
        ("どくけしのみ", "psncureberry"),
        ("にがいきのみ", "bitterberry"),
        ("こおったきのみ", "iceberry"),
        ("こおりなおしのみ", "iceberry"),
        ("やけたきのみ", "burntberry"),
        ("やけどなおしのみ", "burntberry"),
        ("おうごんのみ", "goldberry"),
        ("きのみジュース", "berryjuice"),
        ("ふしぎなきのみ", "mysteryberry"),
        ("きのみ", "berry"),
    ] {
        if text.contains(jp) {
            return Some((id.to_string(), cure));
        }
    }
    None
}

fn extract_copied_move(text: &str, bolds: &[String], suffix: &str) -> Option<String> {
    let dict = jp_dict();
    for b in bolds.iter().rev() {
        if let Some(mid) = dict.lookup_move(b) {
            return Some(mid.to_string());
        }
    }
    let before = text.strip_suffix(suffix)?;
    let (_, after_ha) = before.split_once('は')?;
    dict.lookup_move(after_ha).map(str::to_string)
}

fn extract_thief_item(text: &str) -> Option<String> {
    let before = text.strip_suffix("を奪った！")?;
    let (_, item_raw) = before.rsplit_once("から")?;
    jp_dict().lookup_item(item_raw).map(str::to_string)
}

fn is_bind_damage_cue(text: &str) -> bool {
    text.contains("しめつけられ")
        || text.contains("まきつかれ")
        || text.contains("ほのおのうずに")
        || text.contains("うずしおに")
        || text.contains("からではさまれ")
        || text.contains("とじこめられ")
}

fn is_harmless_narration(text: &str) -> bool {
    text.contains("毒のダメージを受けている")
        || text.contains("火傷のダメージを受けている")
        || text.contains("まきびしのダメージをうけた")
        || text.contains("すなあらしのダメージを受けている")
        || text.contains("攻撃の反動をうけた")
        || text.contains("ＨＰを回復した")
        || text.contains("HPを回復した")
        || text.contains("から体力を吸い取った")
        || text.contains("たいりょくをうばう")
        || text.contains("はのろわれている")
        || text.contains("はあくむにうなされている")
        || text.contains("いきおいあまって地面に激突した")
        || is_bind_damage_cue(text)
}

// ---------------------------------------------------------------------------
// Authoritative Castle `|request|` JSON & bidirectional `ActionTable`
// ---------------------------------------------------------------------------

/// Bidirectional map between `ProtocolAgent` choice strings (`"move thunderbolt"`,
/// `"switch 2"`) and actual Castle `<select Name="MOVE">` form values (`"W1"`, `"C2"`, `"A"`).
#[derive(Clone, Debug, Default)]
pub struct ActionTable {
    /// `"move <id>"` / `"switch <1-based-pos>"` -> Castle form `<option value=...>`
    pub bindings: BTreeMap<String, String>,
    /// Castle `Value="A"` option if present (locked / recharge / charge / Struggle).
    pub auto_value: Option<String>,
}

impl ActionTable {
    pub fn resolve(&self, agent_choice: &str) -> Option<(String, &'static str)> {
        let trimmed = agent_choice.trim();
        if let Some(v) = self.bindings.get(trimmed) {
            return Some((v.clone(), "exact-binding"));
        }
        if let Some(mv) = trimmed.strip_prefix("move ") {
            let norm_key = if toid(mv).starts_with("hiddenpower") {
                "move hiddenpower".to_string()
            } else {
                format!("move {}", toid(mv))
            };
            if let Some(v) = self.bindings.get(&norm_key) {
                return Some((v.clone(), "norm-move-binding"));
            }
            if let Some(auto) = &self.auto_value {
                return Some((auto.clone(), "auto-move"));
            }
        }
        None
    }
}

/// Build the Team Preview `|request|` JSON for `ProtocolAgent::on_request`.
pub fn build_preview_request_json(
    dex: &Dex,
    my_side: usize,
    own_sets: &[PokemonSet],
    preview_own: &[PreviewMonInfo],
) -> String {
    let side_id = if my_side == 0 { "p1" } else { "p2" };
    let pokemon: Vec<Value> = own_sets
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let sp = preview_own
                .get(i)
                .map(|p| p.species.as_str())
                .unwrap_or(&s.species);
            let lv = preview_own.get(i).map(|p| p.level).unwrap_or(s.level);
            let g = preview_own
                .get(i)
                .map(|p| p.gender.as_str())
                .or(s.gender.as_deref())
                .unwrap_or("");
            let details = if g.is_empty() {
                format!("{sp}, L{lv}")
            } else {
                format!("{sp}, L{lv}, {g}")
            };
            let moves: Vec<String> = s.moves.iter().map(|m| toid(m)).collect();
            let max_hp = estimate_set_maxhp(dex, s, lv);
            json!({
                "ident": format!("{side_id}: {sp}"),
                "details": details,
                "condition": format!("{max_hp}/{max_hp}"),
                "active": false,
                "moves": moves,
                "item": toid(&s.item),
            })
        })
        .collect();
    json!({
        "teamPreview": true,
        "maxChosenTeamSize": 3,
        "side": {
            "id": side_id,
            "pokemon": pokemon,
        }
    })
    .to_string()
}

/// Build the authoritative Castle battle / forced-switch `|request|` JSON AND `ActionTable`
/// directly from `<select Name="MOVE">`, `PDAT`, top status table, `TranspiledLlog`, and `ProtocolTracker`.
#[allow(clippy::too_many_arguments)]
pub fn build_battle_request(
    dex: &Dex,
    my_side: usize,
    own_sets: &[PokemonSet],
    preview_own: &[PreviewMonInfo],
    picked: &[usize; 3],
    bt: &ParsedBattleTurn,
    pdat: Option<&ParsedPdat>,
    transpiled: Option<&TranspiledLlog>,
    tracker: &ProtocolTracker,
    phase: TurnPhase,
) -> Result<(String, ActionTable), String> {
    let side_id = if my_side == 0 { "p1" } else { "p2" };
    let mut table = ActionTable::default();
    let (tracker_mons, _) = tracker.snapshot(my_side);

    // 1. Determine active roster slot (must be one of `picked`).
    let top_sp = bt.sides[my_side].species_id.as_deref();
    let active_slot = top_sp
        .and_then(|sp| picked.iter().copied().find(|&slot| preview_own.get(slot).is_some_and(|p| p.species_id == sp)))
        .or_else(|| tracker.side_active_slot(my_side).filter(|s| picked.contains(s)))
        .or_else(|| transpiled.and_then(|t| t.active_slot[my_side]).filter(|s| picked.contains(s)))
        .or_else(|| {
            if phase.is_force_switch() {
                // On forced switch (`CHANGE` / `BATONN`), the outgoing active mon is the picked mon
                // absent from living `C1..C3` switch options.
                let living_switch_sps: Vec<&str> = bt
                    .options
                    .iter()
                    .filter(|o| o.kind == OptionKind::Switch && o.hp.map_or(true, |h| h > 0))
                    .filter_map(|o| o.species_id.as_deref())
                    .collect();
                picked.iter().copied().find(|&slot| {
                    preview_own
                        .get(slot)
                        .is_some_and(|p| !living_switch_sps.contains(&p.species_id.as_str()))
                })
            } else {
                None
            }
        })
        .unwrap_or(picked[0]);

    // 2. Party order: active mon FIRST (position 0 -> `switch 1`), then the other 2 picked mons.
    let mut party_slots = vec![active_slot];
    for &slot in picked {
        if slot != active_slot {
            party_slots.push(slot);
        }
    }

    // 3. Build `side.pokemon` with authoritative HP/status/item from PDAT + top table + `<select>` + LLOG + tracker.
    let mut side_pokemon = Vec::with_capacity(party_slots.len());
    let mut pdat_used = vec![false; pdat.map_or(0, |p| p.mons.len())];
    let mut active_pdat_moves: Option<Vec<(String, i32)>> = None;

    for (pos_idx, &slot) in party_slots.iter().enumerate() {
        let is_active = pos_idx == 0;
        let set = own_sets
            .get(slot)
            .ok_or_else(|| format!("own_sets missing slot {slot}"))?;
        let pm = preview_own.get(slot);
        let sp_id = pm
            .map(|p| p.species_id.as_str())
            .unwrap_or_else(|| set.species.as_str());
        let sp_name = pm.map(|p| p.species.as_str()).unwrap_or(&set.species);
        let lv = pm.map(|p| p.level).unwrap_or(set.level);
        let gender = pm
            .map(|p| p.gender.as_str())
            .or(set.gender.as_deref())
            .unwrap_or("");
        let details = if gender.is_empty() {
            format!("{sp_name}, L{lv}")
        } else {
            format!("{sp_name}, L{lv}, {gender}")
        };

        // Match PDAT row uniquely (supports duplicate species on own team).
        let pdat_mon = pdat.and_then(|pd| {
            pd.mons.iter().enumerate().find_map(|(pi, m)| {
                if !pdat_used[pi] && m.species_id.as_deref() == Some(sp_id) && m.level == lv {
                    pdat_used[pi] = true;
                    Some(m)
                } else {
                    None
                }
            })
        });
        if is_active {
            if let Some(pm_row) = pdat_mon {
                active_pdat_moves = Some(
                    pm_row
                        .moves
                        .iter()
                        .map(|m| (m.move_id.clone(), m.pp))
                        .collect(),
                );
            }
        }

        // Match `<option value="C...">` for bench mons.
        let sw_opt = if !is_active {
            find_switch_option(&bt.options, picked, slot, sp_id)
        } else {
            None
        };

        let tracked_fainted = transpiled
            .and_then(|t| t.fainted[my_side].get(slot).copied())
            .unwrap_or(false)
            || tracker_mons.get(slot).is_some_and(|m| m.fainted);
        let tracked_hp_pair = transpiled
            .and_then(|t| t.last_hp[my_side].get(slot).copied())
            .flatten();
        let tracked_cur_hp = transpiled
            .and_then(|t| t.last_cur_hp[my_side].get(slot).copied())
            .flatten();

        let fallback_max = estimate_set_maxhp(dex, set, lv);
        let (hp, max_hp) = if let Some(m) = pdat_mon {
            (m.hp, m.max_hp.max(1))
        } else if is_active && bt.sides[my_side].hp.is_some() && bt.sides[my_side].max_hp.is_some()
        {
            (
                bt.sides[my_side].hp.unwrap(),
                bt.sides[my_side].max_hp.unwrap().max(1),
            )
        } else if let Some(o) = sw_opt {
            (
                o.hp.unwrap_or(fallback_max),
                o.max_hp.unwrap_or(fallback_max).max(1),
            )
        } else if (is_active && phase == TurnPhase::Change) || tracked_fainted {
            (0, fallback_max)
        } else if let Some((c, m)) = tracked_hp_pair {
            (c, m.max(1))
        } else if let Some(c) = tracked_cur_hp {
            (c.min(fallback_max), fallback_max)
        } else {
            (fallback_max, fallback_max)
        };

        let tracked_st = tracker.mon_status(my_side, slot);
        let raw_st = if hp <= 0 {
            "fnt".to_string()
        } else if let Some(m) = pdat_mon {
            m.status.clone()
        } else if is_active && bt.sides[my_side].status_parsed {
            bt.sides[my_side].status.clone()
        } else if let Some(o) = sw_opt.filter(|o| !o.status.is_empty()) {
            o.status.clone()
        } else if tracked_st != Status::None {
            // Castle `INPUT` bench options display a generic `●` dot instead of spelling out
            // the status name (`どく`/`まひ`); fall back to `ProtocolTracker`'s known status.
            tracked_st.as_str().to_string()
        } else {
            String::new()
        };

        // Preserve `tox` from ProtocolTracker when Castle top table / PDAT shows generic `毒` (`psn`).
        let status = if hp <= 0 {
            "fnt".to_string()
        } else if raw_st == "psn" && is_active && tracked_st == Status::Tox {
            "tox".to_string()
        } else {
            raw_st
        };

        let condition = if hp <= 0 {
            "0 fnt".to_string()
        } else if status.is_empty() {
            format!("{hp}/{max_hp}")
        } else {
            format!("{hp}/{max_hp} {status}")
        };

        let item = pdat_mon
            .map(|m| m.item.clone())
            .or_else(|| {
                transpiled
                    .and_then(|t| t.item_override[my_side].get(slot))
                    .and_then(|o| o.clone())
            })
            .unwrap_or_else(|| toid(&set.item));

        let moves: Vec<String> = set.moves.iter().map(|m| toid(m)).collect();
        side_pokemon.push(json!({
            "ident": format!("{side_id}: {sp_name}"),
            "details": details,
            "condition": condition,
            "active": is_active,
            "moves": moves,
            "item": item,
        }));

        // Bind legal switch option in `ActionTable` (1-based index into `party_slots`).
        if !is_active {
            if let Some(opt) = sw_opt {
                if opt.hp.map_or(true, |h| h > 0) {
                    table
                        .bindings
                        .insert(format!("switch {}", pos_idx + 1), opt.value.clone());
                }
            }
        }
    }

    let side_obj = json!({
        "id": side_id,
        "pokemon": side_pokemon,
    });

    if phase.is_force_switch() {
        return Ok((
            json!({
                "forceSwitch": [true],
                "side": side_obj,
            })
            .to_string(),
            table,
        ));
    }

    // 4. Build `active[0].moves` and `ActionTable` move bindings from `<select Name="MOVE">`.
    let move_opts: Vec<&PbsOption> = bt
        .options
        .iter()
        .filter(|o| o.kind == OptionKind::Move)
        .collect();
    let auto_opt = bt.options.iter().find(|o| o.kind == OptionKind::Auto);
    if let Some(a) = auto_opt {
        table.auto_value = Some(a.value.clone());
    }

    let active_set = &own_sets[active_slot];
    let set_move_keys: Vec<String> = active_set
        .moves
        .iter()
        .map(|m| {
            let k = toid(m);
            if k.starts_with("hiddenpower") {
                "hiddenpower".to_string()
            } else {
                k
            }
        })
        .collect();

    let mut req_moves: Vec<Value> = Vec::new();
    let is_transformed = tracker.mon_is_transformed(my_side, active_slot);
    let has_foreign_move_opt = move_opts.iter().any(|o| {
        o.move_id
            .as_deref()
            .is_some_and(|mid| !set_move_keys.iter().any(|k| k == mid))
    });

    if !move_opts.is_empty() && !has_foreign_move_opt && !is_transformed {
        // Normal moveset: emit all own moves, marking moves omitted from `<select>` as disabled
        // (Castle omits Disabled / non-Encored / 0-PP moves).
        for (m_idx, key) in set_move_keys.iter().enumerate() {
            let opt = move_opts
                .iter()
                .copied()
                .find(|o| o.move_id.as_deref() == Some(key.as_str()))
                .or_else(|| {
                    move_opts
                        .iter()
                        .copied()
                        .find(|o| o.move_id.is_none() && o.slot_index == m_idx + 1)
                });
            let pdat_pp = active_pdat_moves.as_ref().and_then(|ms| {
                ms.iter()
                    .find(|(id, _)| id == key)
                    .map(|(_, pp)| *pp)
            });
            let maxpp = dex
                .moves
                .id(key)
                .map(|mid| {
                    let base = dex.move_static(mid).pp as i32;
                    base + (base / 5) * 3
                });
            if let Some(o) = opt {
                let pp = o.pp.or(pdat_pp);
                let disabled = pp == Some(0);
                if !disabled {
                    table
                        .bindings
                        .insert(format!("move {key}"), o.value.clone());
                }
                req_moves.push(json!({
                    "id": key,
                    "pp": pp,
                    "maxpp": maxpp,
                    "disabled": disabled,
                }));
            } else {
                req_moves.push(json!({
                    "id": key,
                    "pp": pdat_pp,
                    "maxpp": maxpp,
                    "disabled": true,
                }));
            }
        }
    } else if !move_opts.is_empty() {
        // Transform / Mimic / Sketch: follow `<select>` `W1..W4` directly!
        for o in &move_opts {
            if let Some(mid) = &o.move_id {
                let disabled = o.pp == Some(0);
                if !disabled {
                    table
                        .bindings
                        .insert(format!("move {mid}"), o.value.clone());
                }
                let canonical_maxpp = dex.moves.id(mid).map(|id| {
                    let ms = dex.move_static(id);
                    let pp_ups = if ms.no_pp_boosts { 0 } else { 3 };
                    ms.pp * (5 + pp_ups) / 5
                });
                let maxpp = if is_transformed {
                    canonical_maxpp.map(|m| m.min(5)).or(Some(5))
                } else {
                    canonical_maxpp
                };
                req_moves.push(json!({
                    "id": mid,
                    "pp": o.pp,
                    "maxpp": maxpp,
                    "disabled": disabled,
                }));
            }
        }
    } else if let Some(a) = auto_opt {
        // Castle `Value="A"` (no W options): Recharge / 2-turn Charge / Thrash-Rollout lock / Encore / Bide / Struggle.
        let auto_key = tracker
            .own_active_auto_move(dex)
            .unwrap_or_else(|| "struggle".to_string());
        let pdat_pp = active_pdat_moves.as_ref().and_then(|ms| {
            ms.iter()
                .find(|(id, _)| id == &auto_key)
                .map(|(_, pp)| *pp)
        });
        let maxpp = dex.moves.id(&auto_key).map(|mid| {
            let base = dex.move_static(mid).pp as i32;
            base + (base / 5) * 3
        });
        table
            .bindings
            .insert(format!("move {auto_key}"), a.value.clone());
        let mut entry = json!({
            "id": auto_key,
            "disabled": false,
        });
        if let Some(pp) = pdat_pp {
            entry["pp"] = json!(pp);
        }
        if let Some(mp) = maxpp {
            entry["maxpp"] = json!(mp);
        }
        req_moves.push(entry);
    }

    let trapped = !bt
        .options
        .iter()
        .any(|o| o.kind == OptionKind::Switch && o.hp.map_or(true, |h| h > 0));

    Ok((
        json!({
            "active": [{
                "moves": req_moves,
                "trapped": trapped,
            }],
            "side": side_obj,
        })
        .to_string(),
        table,
    ))
}

fn find_switch_option<'a>(
    options: &'a [PbsOption],
    picked: &[usize; 3],
    target_slot: usize,
    target_sp_id: &str,
) -> Option<&'a PbsOption> {
    // 1. Prefer exact `C{c_idx + 1}` matching BOTH picked index and species.
    if let Some(c_idx) = picked.iter().position(|&s| s == target_slot) {
        let want = format!("C{}", c_idx + 1);
        if let Some(opt) = options.iter().find(|o| {
            o.kind == OptionKind::Switch
                && o.value == want
                && o.species_id.as_deref() == Some(target_sp_id)
        }) {
            return Some(opt);
        }
    }
    // 2. Match by species_id (handles Castle reordered C1..C3 slots).
    if let Some(opt) = options
        .iter()
        .find(|o| o.kind == OptionKind::Switch && o.species_id.as_deref() == Some(target_sp_id))
    {
        return Some(opt);
    }
    // 3. Only if species parsing failed on the option label, fall back to `C{c_idx + 1}`.
    if let Some(c_idx) = picked.iter().position(|&s| s == target_slot) {
        let want = format!("C{}", c_idx + 1);
        return options
            .iter()
            .find(|o| o.kind == OptionKind::Switch && o.value == want && o.species_id.is_none());
    }
    None
}

fn estimate_set_maxhp(dex: &Dex, set: &PokemonSet, level: u8) -> i32 {
    let base_hp = dex
        .species
        .id(&toid(&set.species))
        .map(|sid| dex.species.get(sid).base_stats.hp as i32)
        .unwrap_or(100);
    let iv_val = |k: &str| -> i32 {
        set.ivs
            .as_ref()
            .and_then(|m| m.get(k))
            .copied()
            .unwrap_or(31) as i32
    };
    let atk_dv = (iv_val("atk") / 2).min(15);
    let def_dv = (iv_val("def") / 2).min(15);
    let spe_dv = (iv_val("spe") / 2).min(15);
    let spc_dv = (iv_val("spa") / 2).min(15);
    let hp_dv = ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1);
    let ev_hp = set
        .evs
        .as_ref()
        .and_then(|m| m.get("hp"))
        .copied()
        .unwrap_or(255) as i32;
    let effort = (ev_hp / 4).min(63);
    let lv = level.max(1) as i32;
    (((base_hp + hp_dv) * 2 + effort) * lv) / 100 + lv + 10
}
