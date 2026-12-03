//! Clean-room 3-stage pure `LLOG` decoder and incremental sync verifier.
//!
//! Pipeline:
//!   1. Structural segmentation (`html::tokenize` -> banner truncation [T9] -> footer stripping [T8]
//!      -> `<hr>` split -> header `PreviewRoster` -> `<p>` blocks with raw `\n` splitting [T5]).
//!   2. Declarative event parsing into typed `CastleEvent` AST with resolved owning sides
//!      (T2 Sketch, T3 Present, T4 Weather, T6 Roar/Encore, T7 Trainer names & Leech Seed miss,
//!      T10 Confusion cross-block, T11 Pain Split/Leech Seed dual-HP, T12 Disable+Encore abort,
//!      T14 Called moves & 2-turn charges) followed by the named T1 Focus Band / Final Boom pass.
//!   3. Deterministic canonical PS protocol emitter + `sync_llog` prefix/identity/staleness verifier.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::html::{
    extract_p_blocks, split_hr_segments, tokenize, PBlock, Token,
};
use crate::page::{
    decode_preview_from_tokens, parse_banner_text, OutcomeBanner, ParseError, PreviewMon,
    PreviewRoster, TurnForm,
};
use crate::vocab::{fold_fullwidth_ascii, norm_key, Vocab};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlogOptions {
    /// Emit trailing `|upkeep` + `|turn|{N+1}` after the last parsed turn segment.
    /// Set `true` for normal `ACTION=INPUT` move turns; `false` for mid-turn forced
    /// switches (`ACTION=CHANGE` / `ACTION=BATONN`) or completed archived logs.
    pub emit_next_turn_on_tail: bool,
    /// Caller-supplied exact `max_hp` per `(side, roster_slot)` observed from live form top table.
    pub known_max_hp: [HashMap<usize, i32>; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealSource {
    Leftovers,
    GoldBerry,
    BerryJuice,
    Berry,
    Drain,
    Rest,
    Present,
    Move,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DamageSource {
    Attack,
    Poison,
    Burn,
    Confusion,
    Spikes,
    Sandstorm,
    Curse,
    Nightmare,
    LeechSeed,
    Recoil,
    HighJumpKick,
    Substitute,
    BellyDrum,
    Bind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "source", rename_all = "snake_case")]
pub enum HpChangeKind {
    Damage(DamageSource),
    Heal(HealSource),
    PainSplit,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cure", rename_all = "snake_case")]
pub enum BerryCureKind {
    Confusion,
    Status { status: String },
    Hp,
    Pp { move_id: Option<String> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum CastleEvent {
    Switch { side: usize, slot: usize },
    Drag { side: usize, slot: usize },
    BerserkGene { side: usize, slot: usize },
    MoveDecl {
        side: usize,
        slot: usize,
        move_id: String,
        caller: Option<String>,
    },
    TwoTurnCharge {
        side: usize,
        slot: usize,
        move_id: String,
        caller: Option<String>,
        emit_move: bool,
    },
    Crit { target_side: usize, target_slot: usize },
    SuperEffective { target_side: usize, target_slot: usize },
    Resisted { target_side: usize, target_slot: usize },
    Immune { target_side: usize, target_slot: usize },
    Ohko,
    Miss {
        actor_side: usize,
        actor_slot: usize,
        target_side: Option<usize>,
        target_slot: Option<usize>,
    },
    Fail { actor_side: usize, actor_slot: usize },
    ProtectBlock { target_side: usize, target_slot: usize },
    EndureTrigger { target_side: usize, target_slot: usize },
    Cant { side: usize, slot: usize, reason: String },
    ConfusionActivate { side: usize, slot: usize },
    ConfusionStart { side: usize, slot: usize },
    ConfusionEnd { side: usize, slot: usize },
    Wake { side: usize, slot: usize },
    Thaw { side: usize, slot: usize, is_eot: bool },
    SketchCopy { side: usize, slot: usize, move_id: String },
    MimicCopy { side: usize, slot: usize, move_id: String },
    Transform {
        side: usize,
        slot: usize,
        target_side: usize,
        target_slot: usize,
    },
    TypeChange {
        side: usize,
        slot: usize,
        en_type: Option<String>,
    },
    ThiefSteal {
        thief_side: usize,
        thief_slot: usize,
        victim_side: usize,
        victim_slot: usize,
        item_id: String,
    },
    DisableStart {
        target_side: usize,
        target_slot: usize,
        move_id: String,
    },
    DisableEnd { side: usize, slot: usize },
    EncoreStart { target_side: usize, target_slot: usize },
    EncoreEnd { side: usize, slot: usize },
    Trapped { target_side: usize, target_slot: usize },
    RapidSpinFree { side: usize, slot: usize },
    AttractStart { target_side: usize, target_slot: usize },
    SubstituteStart { side: usize, slot: usize },
    SubstituteHit { target_side: usize, target_slot: usize },
    SubstituteEnd { target_side: usize, target_slot: usize },
    SingleTurn { side: usize, slot: usize, effect: String },
    DestinyBondArm { side: usize, slot: usize },
    DestinyBondKo {
        actor_side: usize,
        actor_slot: usize,
        victim_side: usize,
        victim_slot: usize,
    },
    FocusEnergy { side: usize, slot: usize },
    LeechSeedStart { target_side: usize, target_slot: usize },
    CurseStart { target_side: usize, target_slot: usize },
    NightmareStart { target_side: usize, target_slot: usize },
    PerishSongStart { targets: Vec<(usize, usize)> },
    PerishCount { side: usize, slot: usize, count: i32 },
    BellyDrum { side: usize, slot: usize },
    Haze,
    SideStart { side: usize, condition: String },
    SideEnd { side: usize, condition: String },
    Weather { kind: String, upkeep: bool },
    HealBell { side: usize, slot: Option<usize> },
    StatusInflict {
        side: usize,
        slot: usize,
        status: String,
        from_rest: bool,
    },
    BerryConsume {
        side: usize,
        slot: usize,
        item_id: String,
        cure: BerryCureKind,
    },
    Boost {
        side: usize,
        slot: usize,
        stat: String,
        delta: i8,
    },
    BindActivate {
        target_side: usize,
        target_slot: usize,
        actor_side: usize,
        actor_slot: usize,
        move_id: String,
    },
    Faint { side: usize, slot: usize },
    HpChange {
        side: usize,
        slot: usize,
        old_hp: i32,
        raw_new_hp: i32,
        effective_new_hp: i32,
        kind: HpChangeKind,
        move_context: Option<String>,
        actor_side: Option<usize>,
        focus_band_survived: bool,
        final_boom_ko: bool,
    },
    Narration { text: String, is_eot_cue: bool },
    Unknown { text: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnEvents {
    pub turn: u16,
    pub events: Vec<CastleEvent>,
    pub saw_eot_phase: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlogState {
    pub players: [String; 2],
    pub rosters: [Vec<PreviewMon>; 2],
    pub opening_leads: [Option<usize>; 2],
    pub lines: Vec<String>,
    pub turns_seen: u16,
    pub active_slot: [Option<usize>; 2],
    pub appeared: [Vec<bool>; 2],
    pub last_hp: [Vec<Option<(i32, i32)>>; 2],
    pub last_cur_hp: [Vec<Option<i32>>; 2],
    pub fainted: [Vec<bool>; 2],
    pub item_override: [Vec<Option<String>>; 2],
    pub outcome_banner: Option<OutcomeBanner>,
    pub post_win_truncated: bool,
    pub traps_seen: BTreeMap<String, usize>,
    pub turns: Vec<TurnEvents>,
    pub unknown_lines: Vec<String>,
}

/// Emit `|poke|` preview lines + `|teampreview|3` from `PreviewRoster`.
pub fn preview_protocol_lines(preview: &PreviewRoster) -> Vec<String> {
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

fn format_details(m: &PreviewMon) -> String {
    if m.gender.is_empty() {
        format!("{}, L{}", m.species, m.level)
    } else {
        format!("{}, L{}, {}", m.species, m.level, m.gender)
    }
}

fn format_ident(side_idx: usize, mon: &PreviewMon) -> String {
    let slot_tag = if side_idx == 0 { "p1a" } else { "p2a" };
    format!("{slot_tag}: {}", mon.species)
}

fn is_footer_block(blk: &PBlock) -> bool {
    let is_right = blk.align.as_deref() == Some("right");
    let compact: String = blk
        .lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<String>()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if matches!(compact.as_str(), "戻る" | "データ／戻る" | "データ/戻る") {
        return true;
    }
    if is_right && !blk.links.is_empty() {
        let all_nav_links = blk.links.iter().all(|l| {
            let h = l.href.to_ascii_lowercase();
            h.contains("ps.html")
                || h.contains("action=pdat")
                || h.contains("action=slog")
                || h.contains("action=llog")
        });
        if all_nav_links
            && blk
                .lines
                .iter()
                .all(|l| l.text.contains("戻る") || l.text.contains("データ") || l.text.contains("ログ"))
        {
            return true;
        }
    }
    false
}

/// Find the FIRST official `GoldenRod|Black` `WIN`/`DRAW`/`LOSE` `<font>` banner in `tokens`.
/// Returns `(cut_token_idx, banner, post_win_truncated)`.
fn find_first_end_banner(tokens: &[Token]) -> Option<(usize, OutcomeBanner, bool)> {
    let mut i = 0usize;
    while i < tokens.len() {
        if let Token::StartTag { name, attrs, .. } = &tokens[i] {
            if name == "font" {
                let color = Token::attr(attrs, "color").map(|s| s.trim().to_ascii_lowercase());
                if matches!(color.as_deref(), Some("goldenrod" | "black")) {
                    let mut j = i + 1;
                    let mut inner_text = String::new();
                    while j < tokens.len() {
                        match &tokens[j] {
                            Token::EndTag { name } if name == "font" => break,
                            Token::StartTag { name, .. } if name == "font" => break,
                            Token::Text(s) => inner_text.push_str(s),
                            _ => {}
                        }
                        j += 1;
                    }
                    if let Some(banner) = parse_banner_text(&inner_text) {
                        let after_idx = if matches!(tokens.get(j), Some(Token::EndTag { name }) if name == "font")
                        {
                            j + 1
                        } else {
                            j
                        };
                        let post_win_truncated = has_non_footer_tail(&tokens[after_idx..]);
                        return Some((i, banner, post_win_truncated));
                    }
                }
            }
        }
        i += 1;
    }
    None
}

fn has_non_footer_tail(tail: &[Token]) -> bool {
    let mut i = 0usize;
    while i < tail.len() {
        match &tail[i] {
            Token::StartTag { name, .. } if name == "p" => {
                let start = i;
                i += 1;
                while i < tail.len() {
                    match &tail[i] {
                        Token::EndTag { name } if name == "p" => {
                            i += 1;
                            break;
                        }
                        Token::StartTag { name, .. } if name == "p" || name == "hr" => break,
                        _ => i += 1,
                    }
                }
                let blocks = extract_p_blocks(&tail[start..i]);
                if blocks
                    .iter()
                    .any(|b| !b.lines.is_empty() && !is_footer_block(b))
                {
                    return true;
                }
            }
            Token::Text(s) => {
                if !s.trim().is_empty() {
                    return true;
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    false
}

fn filter_turn_blocks(tokens: &[Token]) -> Vec<PBlock> {
    extract_p_blocks(tokens)
        .into_iter()
        .filter(|b| !b.lines.is_empty() && !is_footer_block(b))
        .collect()
}

fn block_align_side(blk: &PBlock) -> Option<usize> {
    match blk.align.as_deref() {
        Some("left") => Some(0),
        Some("right") => Some(1),
        _ => None,
    }
}

fn block_alt_side(blk: &PBlock, players: &[String; 2]) -> Option<usize> {
    let p1 = format!("{}の", players[0]);
    let p2 = format!("{}の", players[1]);
    for alt in &blk.img_alts {
        if alt == &p1 {
            return Some(0);
        }
        if alt == &p2 {
            return Some(1);
        }
    }
    None
}

/// Match a switch / send-out line using exact raw player names (Trap 7 safe).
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

fn find_roster_slot(roster: &[PreviewMon], raw_species: &str, vocab: &Vocab) -> Option<usize> {
    if let Some(sp_id) = vocab.lookup_species(raw_species) {
        if let Some(pos) = roster.iter().position(|m| m.species_id == sp_id) {
            return Some(pos);
        }
    }
    let norm = norm_key(raw_species, true);
    roster.iter().position(|m| m.species_jp_norm == norm)
}

fn parse_hp_change_line(text: &str) -> Option<(String, i32, i32)> {
    static RE_HP: OnceLock<Regex> = OnceLock::new();
    let re = RE_HP.get_or_init(|| Regex::new(r"^(.+?)の\s*HP\s*(\d+)\s*→\s*(\d+)$").unwrap());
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

fn parse_two_turn_charge_line(text: &str) -> Option<&'static str> {
    if text.contains("のまわりを空気がうずまく") {
        Some("razorwind")
    } else if text.contains("ひかりを吸収") || text.contains("ひかりをきゅうしゅう") {
        Some("solarbeam")
    } else if text.contains("空高く飛び上がった")
        || text.contains("そらたかく")
        || text.contains("空に飛び立った")
    {
        Some("fly")
    } else if text.contains("穴を掘った")
        || text.contains("あなをほった")
        || text.contains("地中に潜った")
        || text.contains("ちちゅうにもぐった")
    {
        Some("dig")
    } else if text.contains("首をひっこめた") || text.contains("くびをひっこめた") {
        Some("skullbash")
    } else if text.contains("激しい光に包まれた")
        || text.contains("激しい光が包む")
        || text.contains("ひかりにつつまれた")
    {
        Some("skyattack")
    } else {
        None
    }
}

fn is_bind_move_id(id: &str) -> bool {
    matches!(id, "bind" | "wrap" | "firespin" | "clamp" | "whirlpool")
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

fn parse_boost_or_confusion(
    text: &str,
    bolds: &[String],
    side: usize,
    slot: usize,
    vocab: &Vocab,
) -> Option<CastleEvent> {
    if text.ends_with("は混乱した！") {
        return Some(CastleEvent::ConfusionStart { side, slot });
    }
    let delta: i8 = if text.contains("ぐ〜んとあがった")
        || text.contains("ぐ～んとあがった")
        || text.contains("ぐーんとあがった")
    {
        2
    } else if text.contains("があがった") {
        1
    } else if text.contains("がくっとさがった")
        || text.contains("がく〜んとさがった")
        || text.contains("がく～んとさがった")
    {
        -2
    } else if text.contains("がさがった") {
        -1
    } else {
        return None;
    };
    let stat = bolds
        .iter()
        .find_map(|b| vocab.lookup_stat(b))
        .or_else(|| {
            for (jp, st) in [
                ("こうげき", "atk"),
                ("攻撃", "atk"),
                ("ぼうぎょ", "def"),
                ("防御", "def"),
                ("とくこう", "spa"),
                ("特攻", "spa"),
                ("とくぼう", "spd"),
                ("特防", "spd"),
                ("すばやさ", "spe"),
                ("素早さ", "spe"),
                ("めいちゅう", "accuracy"),
                ("命中", "accuracy"),
                ("かいひ", "evasion"),
                ("回避", "evasion"),
            ] {
                if text.contains(jp) {
                    return Some(st);
                }
            }
            None
        })?;
    Some(CastleEvent::Boost {
        side,
        slot,
        stat: stat.to_string(),
        delta,
    })
}

fn parse_berry_line(
    text: &str,
    bolds: &[String],
    cur_actor: Option<usize>,
    side: usize,
    cur_move_id: Option<&str>,
    vocab: &Vocab,
) -> Option<(String, BerryCureKind)> {
    let cure = if text.contains("でこんらんを回復") {
        BerryCureKind::Confusion
    } else if text.contains("でめをさました") {
        BerryCureKind::Status {
            status: "slp".to_string(),
        }
    } else if text.contains("でまひをなおした") {
        BerryCureKind::Status {
            status: "par".to_string(),
        }
    } else if text.contains("でどくをなおした") {
        BerryCureKind::Status {
            status: "psn".to_string(),
        }
    } else if text.contains("でやけどをなおした") {
        BerryCureKind::Status {
            status: "brn".to_string(),
        }
    } else if text.contains("でこおりをとかした") {
        BerryCureKind::Status {
            status: "frz".to_string(),
        }
    } else if text.contains("でＨＰを回復") || text.contains("でHPを回復") {
        BerryCureKind::Hp
    } else if text.contains("でＰＰを回復") || text.contains("でPPを回復") {
        let mv_opt = extract_mystery_berry_move(text, bolds, vocab)
            .or_else(|| (cur_actor == Some(side)).then(|| cur_move_id.map(str::to_string)).flatten());
        BerryCureKind::Pp { move_id: mv_opt }
    } else {
        return None;
    };

    for b in bolds {
        if let Some(id) = vocab.lookup_item(b) {
            return Some((id.to_string(), cure));
        }
    }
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

fn extract_mystery_berry_move(text: &str, bolds: &[String], vocab: &Vocab) -> Option<String> {
    for b in bolds.iter().rev() {
        if let Some(mid) = vocab.lookup_move(b) {
            return Some(mid.to_string());
        }
    }
    let folded = fold_fullwidth_ascii(text);
    let before_pp = folded.split("のPPを回復").next().filter(|s| s.len() < folded.len())?;
    let mv_part = before_pp.rsplit_once('で').map(|(_, r)| r).unwrap_or(before_pp);
    vocab.lookup_move(mv_part).map(str::to_string)
}

fn extract_copied_move(text: &str, bolds: &[String], suffix: &str, vocab: &Vocab) -> Option<String> {
    for b in bolds.iter().rev() {
        if let Some(mid) = vocab.lookup_move(b) {
            return Some(mid.to_string());
        }
    }
    let before = text.strip_suffix(suffix)?;
    let (_, after_ha) = before.split_once('は')?;
    vocab.lookup_move(after_ha).map(str::to_string)
}

fn extract_typechange_en(text: &str, bolds: &[String], vocab: &Vocab) -> Option<&'static str> {
    for b in bolds.iter().rev() {
        if let Some(en) = vocab.lookup_type(b) {
            return Some(en);
        }
    }
    let before = text.split("タイプを自分に貼り付けた").next()?;
    let after_ha = before.rsplit_once('は').map(|(_, r)| r).unwrap_or(before);
    vocab.lookup_type(after_ha)
}

fn extract_thief_item(text: &str, vocab: &Vocab) -> Option<String> {
    let before = text.strip_suffix("を奪った！")?;
    let (_, item_raw) = before.rsplit_once("から")?;
    vocab.lookup_item(item_raw).map(str::to_string)
}

fn bump_trap(traps: &mut BTreeMap<String, usize>, key: &str) {
    *traps.entry(key.to_string()).or_insert(0) += 1;
}

fn fold_explicit_two_turn_charges(events: &mut Vec<CastleEvent>) {
    let mut i = 0usize;
    while i + 1 < events.len() {
        let should_fold = match (&events[i], &events[i + 1]) {
            (
                CastleEvent::MoveDecl {
                    side: s1,
                    slot: sl1,
                    move_id: m1,
                    ..
                },
                CastleEvent::TwoTurnCharge {
                    side: s2,
                    slot: sl2,
                    move_id: m2,
                    emit_move: false,
                    ..
                },
            ) => s1 == s2 && sl1 == sl2 && m1 == m2,
            _ => false,
        };
        if should_fold {
            let caller = match events.remove(i) {
                CastleEvent::MoveDecl { caller, .. } => caller,
                _ => unreachable!(),
            };
            if let CastleEvent::TwoTurnCharge {
                emit_move,
                caller: charge_caller,
                ..
            } = &mut events[i]
            {
                *emit_move = true;
                if charge_caller.is_none() {
                    *charge_caller = caller;
                }
            }
        } else {
            i += 1;
        }
    }
}

/// Named T1 landmine pass operating on **side-resolved** `CastleEvent`s:
/// - Distinguishes genuine Focus Band / False Swipe `HP X→0` survival from real KOs
///   (immune to mirrored Leech Seed dual-HP blocks because every `HpChange` already carries
///   its resolved `(side, slot)`!).
/// - Handles final-turn Selfdestruct/Explosion double-KO where `PS.cgi` omits the victim's
///   `は倒れた。。` line right before the `WIN!` banner.
fn resolve_t1_focus_band_and_final_boom(
    events: &mut Vec<CastleEvent>,
    is_last_turn: bool,
    has_win_banner: bool,
    traps: &mut BTreeMap<String, usize>,
) {
    let mut pending_final_faints: Vec<(usize, usize, usize)> = Vec::new();
    let n = events.len();
    for i in 0..n {
        let (side, slot, raw_new, move_ctx, actor_side) = match &events[i] {
            CastleEvent::HpChange {
                side,
                slot,
                raw_new_hp,
                move_context,
                actor_side,
                kind: HpChangeKind::Damage(_),
                ..
            } if *raw_new_hp == 0 => (*side, *slot, *raw_new_hp, move_context.clone(), *actor_side),
            _ => continue,
        };
        let _ = raw_new;

        // Look ahead on RESOLVED events for a matching Faint before another HP change of the
        // same `(side, slot)` or a new MoveDecl/TwoTurnCharge.
        let mut will_faint = false;
        for ev in &events[i + 1..] {
            match ev {
                CastleEvent::Faint {
                    side: fs,
                    slot: fsl,
                } if *fs == side && *fsl == slot => {
                    will_faint = true;
                    break;
                }
                CastleEvent::HpChange {
                    side: hs,
                    slot: hsl,
                    ..
                } if *hs == side && *hsl == slot => {
                    break;
                }
                CastleEvent::MoveDecl { .. } | CastleEvent::TwoTurnCharge { .. } => {
                    break;
                }
                _ => {}
            }
        }

        if will_faint {
            continue;
        }

        // Check final-turn Explosion/Selfdestruct double-KO exception.
        let has_later_side_activity = events[i + 1..].iter().any(|ev| match ev {
            CastleEvent::Switch { side: s, .. }
            | CastleEvent::Drag { side: s, .. }
            | CastleEvent::MoveDecl { side: s, .. }
            | CastleEvent::TwoTurnCharge { side: s, .. }
            | CastleEvent::Cant { side: s, .. }
            | CastleEvent::HpChange { side: s, .. }
            | CastleEvent::BerryConsume { side: s, .. }
            | CastleEvent::Boost { side: s, .. } => *s == side,
            _ => false,
        });
        let is_final_boom_ko = is_last_turn
            && has_win_banner
            && matches!(move_ctx.as_deref(), Some("selfdestruct" | "explosion"))
            && actor_side == Some(1 - side)
            && !has_later_side_activity;

        if is_final_boom_ko {
            if let CastleEvent::HpChange {
                effective_new_hp,
                final_boom_ko,
                ..
            } = &mut events[i]
            {
                *effective_new_hp = 0;
                *final_boom_ko = true;
            }
            bump_trap(traps, "trap1_final_boom_omitted_faint");
            pending_final_faints.push((i, side, slot));
        } else {
            if let CastleEvent::HpChange {
                effective_new_hp,
                focus_band_survived,
                ..
            } = &mut events[i]
            {
                *effective_new_hp = 1;
                *focus_band_survived = true;
            }
            bump_trap(traps, "trap1_hp_zero_survive");
        }
    }

    // Insert synthetic terminal `Faint` immediately after each final-boom HP change (reverse order).
    for (idx, side, slot) in pending_final_faints.into_iter().rev() {
        events.insert(idx + 1, CastleEvent::Faint { side, slot });
    }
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
    let in_bounds = |v: i32| v > 0 && bounds.is_none_or(|(lo, hi)| v >= lo && v <= hi);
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

/// Pure 3-stage `LLOG` HTML -> `LlogState` decoder.
pub fn decode_llog(
    llog_html: &str,
    preview_fallback: Option<&PreviewRoster>,
    opts: &LlogOptions,
    vocab: &Vocab,
) -> Result<LlogState, ParseError> {
    // Stage 1: Structural segmentation
    let all_tokens = tokenize(llog_html);
    let (working_tokens, outcome_banner, post_win_truncated) =
        if let Some((cut_idx, banner, truncated)) = find_first_end_banner(&all_tokens) {
            (&all_tokens[..cut_idx], Some(banner), truncated)
        } else {
            (&all_tokens[..], None, false)
        };
    let has_win_banner = matches!(outcome_banner, Some(OutcomeBanner::Win { .. }));

    let mut segments = split_hr_segments(working_tokens);
    let parsed_header = segments
        .first()
        .and_then(|hdr| decode_preview_from_tokens(hdr, vocab).ok());
    let preview = match (parsed_header, preview_fallback) {
        (Some(h), _) => h,
        (None, Some(fb)) => fb.clone(),
        (None, None) => {
            return Err(ParseError(
                "LLOG missing parsable header and no preview fallback".to_string(),
            ))
        }
    };

    let players = [preview.p1_name.clone(), preview.p2_name.clone()];
    let rosters = [preview.p1_mons.clone(), preview.p2_mons.clone()];

    // Drop trailing empty turn segments (e.g. trailing `<hr>` or footer-only tail after `<hr>`).
    while segments.len() > 2 && filter_turn_blocks(segments.last().unwrap()).is_empty() {
        segments.pop();
    }

    let mut traps_seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut unknown_lines: Vec<String> = Vec::new();
    let mut active_parse: [Option<usize>; 2] = [None, None];
    let mut opening_leads: [Option<usize>; 2] = [None, None];
    let mut all_turn_events: Vec<TurnEvents> = Vec::new();

    // Stage 2a: Turn 0 (leads + switch-in Berserk Gene / boosts / confusion)
    let mut has_turn_zero = false;
    if segments.len() >= 2 {
        let t0_blocks = filter_turn_blocks(&segments[1]);
        let mut t0_events = Vec::new();
        for blk in &t0_blocks {
            let align = block_align_side(blk);
            let alt = block_alt_side(blk, &players);
            let eff_side = alt.or(align);
            for ln in &blk.lines {
                let text = ln.text.as_str();
                if let Some((s_idx, _, in_sp)) = match_switch_line(text, &players, align) {
                    if players[s_idx].contains('は') {
                        bump_trap(&mut traps_seen, "trap7_player_has_ha");
                    }
                    if let Some(slot) = find_roster_slot(&rosters[s_idx], in_sp, vocab) {
                        has_turn_zero = true;
                        active_parse[s_idx] = Some(slot);
                        if opening_leads[s_idx].is_none() {
                            opening_leads[s_idx] = Some(slot);
                        }
                        t0_events.push(CastleEvent::Switch { side: s_idx, slot });
                    }
                    continue;
                }
                if text.contains("はかいのいでんしがさどうした") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            t0_events.push(CastleEvent::BerserkGene { side: s, slot });
                        }
                    }
                    continue;
                }
                if let Some(s) = eff_side {
                    if let Some(slot) = active_parse[s] {
                        if let Some(ev) = parse_boost_or_confusion(text, &ln.bolds, s, slot, vocab) {
                            t0_events.push(ev);
                            continue;
                        }
                    }
                }
                unknown_lines.push(text.to_string());
                t0_events.push(CastleEvent::Unknown {
                    text: text.to_string(),
                });
            }
        }
        all_turn_events.push(TurnEvents {
            turn: 0,
            events: t0_events,
            saw_eot_phase: false,
        });
    }

    // Stage 2b: Turns 1..=n_turns
    let n_turns = segments.len().saturating_sub(2);
    for t_idx in 1..=n_turns {
        let blocks = filter_turn_blocks(&segments[t_idx + 1]);
        let is_last = t_idx == n_turns;

        let mut events: Vec<CastleEvent> = Vec::new();
        let mut cur_actor: Option<usize> = None;
        let mut cur_move_id: Option<String> = None;
        let mut caller_move: Option<&'static str> = None;
        let mut pending_confusion_self_hit: Option<usize> = None;
        let mut emitted_sleep_cant: [bool; 2] = [false, false];
        let mut saw_eot_phase = false;

        for (bi, blk) in blocks.iter().enumerate() {
            let align = block_align_side(blk);
            let alt = block_alt_side(blk, &players);
            let eff_side = alt.or(align);

            if align.is_none() && alt.is_none() {
                bump_trap(&mut traps_seen, "trap4_center_weather");
            }
            if blk.lines.len() >= 2
                && (blk.lines[0].text.contains("はのろわれている！")
                    || blk.lines[0].text.contains("はあくむにうなされている！"))
            {
                bump_trap(&mut traps_seen, "trap5_curse_nightmare_newline");
            }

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

                // 1. Switch / send-out (Trap 7 exact player name matching)
                if let Some((s_idx, _, in_sp)) = match_switch_line(text, &players, align) {
                    if players[s_idx].contains('は') {
                        bump_trap(&mut traps_seen, "trap7_player_has_ha");
                    }
                    emitted_sleep_cant[s_idx] = false;
                    if let Some(slot) = find_roster_slot(&rosters[s_idx], in_sp, vocab) {
                        cur_actor = Some(s_idx);
                        cur_move_id = None;
                        caller_move = None;
                        pending_confusion_self_hit = None;
                        active_parse[s_idx] = Some(slot);
                        events.push(CastleEvent::Switch { side: s_idx, slot });
                    }
                    continue;
                }

                // 2. Roar / Whirlwind drag-in (Trap 6: uses attacker's ALT!)
                if let Some(sp_raw) = text.strip_suffix("が戦闘にひきずりだされた！") {
                    bump_trap(&mut traps_seen, "trap6_roar_encore_alt");
                    let drag_side = cur_actor
                        .map(|a| 1 - a)
                        .or_else(|| eff_side.map(|s| 1 - s));
                    if let Some(ds) = drag_side {
                        emitted_sleep_cant[ds] = false;
                        if let Some(slot) = find_roster_slot(&rosters[ds], sp_raw, vocab) {
                            active_parse[ds] = Some(slot);
                            events.push(CastleEvent::Drag { side: ds, slot });
                        }
                    }
                    continue;
                }

                // 3. Berserk Gene on switch-in
                if text.contains("はかいのいでんしがさどうした") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::BerserkGene { side: s, slot });
                        }
                    }
                    continue;
                }

                // 4. Move declaration: `<B>Sp</B>の<B>Move</B>！`
                if let (Some(s), true) = (eff_side, text.ends_with('！') && ln.bolds.len() >= 2) {
                    let sp_raw = &ln.bolds[0];
                    let mv_raw = &ln.bolds[1];
                    if text == format!("{sp_raw}の{mv_raw}！") {
                        pending_confusion_self_hit = None;
                        // T12: Disabled + Encored move abort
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
                            find_roster_slot(&rosters[s], sp_raw, vocab),
                            vocab.lookup_move(mv_raw).map(str::to_string),
                        ) {
                            // T2: Sketch printed as Attract (`メロメロ！` followed by `をスケッチした！`)
                            if mv_id == "attract" {
                                let mut has_sketch = blk.lines[li + 1..]
                                    .iter()
                                    .any(|x| x.text.contains("をスケッチした！"));
                                if !has_sketch {
                                    if let Some(next_blk) = blocks.get(bi + 1) {
                                        let next_eff =
                                            block_alt_side(next_blk, &players)
                                                .or_else(|| block_align_side(next_blk));
                                        if next_eff == Some(s) {
                                            has_sketch = next_blk
                                                .lines
                                                .iter()
                                                .take(2)
                                                .any(|x| x.text.contains("をスケッチした！"));
                                        }
                                    }
                                }
                                if has_sketch {
                                    bump_trap(&mut traps_seen, "trap2_sketch_attract_misprint");
                                    mv_id = "sketch".to_string();
                                }
                            }

                            active_parse[s] = Some(slot);
                            let from_caller = if cur_actor == Some(s) {
                                caller_move.take()
                            } else {
                                caller_move = None;
                                None
                            };
                            events.push(CastleEvent::MoveDecl {
                                side: s,
                                slot,
                                move_id: mv_id.clone(),
                                caller: from_caller.map(str::to_string),
                            });
                            cur_actor = Some(s);
                            cur_move_id = Some(mv_id.clone());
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

                // 4b. Two-turn charge lines (T14: normal OR Metronome/Mirror Move headerless)
                if let Some(charge_id) = parse_two_turn_charge_line(text) {
                    if let Some(s) = eff_side.or(cur_actor) {
                        if let Some(slot) = active_parse[s] {
                            pending_confusion_self_hit = None;
                            let from_caller = if cur_actor == Some(s) {
                                caller_move.take()
                            } else {
                                caller_move = None;
                                None
                            };
                            let emit_move = from_caller.is_some()
                                || !(cur_actor == Some(s)
                                    && cur_move_id.as_deref() == Some(charge_id));
                            events.push(CastleEvent::TwoTurnCharge {
                                side: s,
                                slot,
                                move_id: charge_id.to_string(),
                                caller: from_caller.map(str::to_string),
                                emit_move,
                            });
                            cur_actor = Some(s);
                            cur_move_id = Some(charge_id.to_string());
                        }
                    }
                    continue;
                }

                // 5. Combat modifiers: Crit / Effectiveness / OHKO / Miss / Fail / Protect / Endure
                if text == "急所にあたった！" || text == "急所に当たった！" {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active_parse[1 - a] {
                            events.push(CastleEvent::Crit {
                                target_side: 1 - a,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text == "効果抜群だ！" || text.contains("こうかはばつぐん") {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active_parse[1 - a] {
                            events.push(CastleEvent::SuperEffective {
                                target_side: 1 - a,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.contains("効果はイマイチ") || text.contains("こうかはいまひとつ") {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active_parse[1 - a] {
                            events.push(CastleEvent::Resisted {
                                target_side: 1 - a,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("には効果がないようだ・・")
                    || text.ends_with("には効かないようだ・・")
                    || text.contains("こうかがないみたいだ")
                {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active_parse[1 - a] {
                            events.push(CastleEvent::Immune {
                                target_side: 1 - a,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.contains("一撃必殺") {
                    events.push(CastleEvent::Ohko);
                    continue;
                }
                if text.contains("攻撃ははずれた") || text.contains("攻撃は外れた") {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(aslot) = active_parse[a] {
                            events.push(CastleEvent::Miss {
                                actor_side: a,
                                actor_slot: aslot,
                                target_side: active_parse[1 - a].map(|_| 1 - a),
                                target_slot: active_parse[1 - a],
                            });
                        }
                    }
                    continue;
                }
                if text.contains("しかし、うまくきまらなかった")
                    || text.contains("しかしＨＰがたりなかった")
                    || text.contains("しかしHPがたりなかった")
                    || text.contains("しかし交換できるポケモンがいなかった")
                {
                    if cur_move_id.as_deref() == Some("leechseed")
                        && text.contains("うまくきまらなかった")
                    {
                        bump_trap(&mut traps_seen, "trap7_leech_seed_miss");
                    }
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(aslot) = active_parse[a] {
                            events.push(CastleEvent::Fail {
                                actor_side: a,
                                actor_slot: aslot,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("はまもっている！") {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active_parse[1 - a] {
                            events.push(CastleEvent::ProtectBlock {
                                target_side: 1 - a,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("はこらえている！") {
                    if let Some(a) = cur_actor.or(eff_side) {
                        if let Some(ts) = active_parse[1 - a] {
                            events.push(CastleEvent::EndureTrigger {
                                target_side: 1 - a,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }

                // 6. Cant-move / Confusion / Wake / Thaw
                if let Some(s) = eff_side {
                    if let Some(slot) = active_parse[s] {
                        if text.ends_with("はぐうぐう眠っている") || text.ends_with("は眠っていて動けない！")
                        {
                            if !emitted_sleep_cant[s] {
                                emitted_sleep_cant[s] = true;
                                events.push(CastleEvent::Cant {
                                    side: s,
                                    slot,
                                    reason: "slp".to_string(),
                                });
                            }
                            continue;
                        }
                        if text.ends_with("はからだが痺れて動けない！") {
                            events.push(CastleEvent::Cant {
                                side: s,
                                slot,
                                reason: "par".to_string(),
                            });
                            continue;
                        }
                        if text.ends_with("は凍っていて動けない！") {
                            events.push(CastleEvent::Cant {
                                side: s,
                                slot,
                                reason: "frz".to_string(),
                            });
                            continue;
                        }
                        if text.ends_with("はひるんだ！") {
                            events.push(CastleEvent::Cant {
                                side: s,
                                slot,
                                reason: "flinch".to_string(),
                            });
                            continue;
                        }
                        if text.ends_with("は反動で動けない！") {
                            events.push(CastleEvent::Cant {
                                side: s,
                                slot,
                                reason: "recharge".to_string(),
                            });
                            continue;
                        }
                        if text.ends_with("はメロメロで技がだせなかった！") {
                            events.push(CastleEvent::Cant {
                                side: s,
                                slot,
                                reason: "Attract".to_string(),
                            });
                            continue;
                        }
                        if text.ends_with("は封じられている！") {
                            events.push(CastleEvent::Cant {
                                side: s,
                                slot,
                                reason: "Disable".to_string(),
                            });
                            continue;
                        }
                        if text.ends_with("は混乱している") {
                            events.push(CastleEvent::ConfusionActivate { side: s, slot });
                            continue;
                        }
                        if text.ends_with("はわけもわからず自分を攻撃した！") {
                            pending_confusion_self_hit = Some(s);
                            events.push(CastleEvent::Narration {
                                text: text.to_string(),
                                is_eot_cue: false,
                            });
                            continue;
                        }
                        if text.ends_with("は正気に戻った！") {
                            events.push(CastleEvent::ConfusionEnd { side: s, slot });
                            continue;
                        }
                        if text.ends_with("は目を覚ました！") {
                            events.push(CastleEvent::Wake { side: s, slot });
                            continue;
                        }
                        if text.ends_with("の氷がとけた！") {
                            let is_eot = cur_move_id.as_deref().is_none_or(|m| {
                                !matches!(
                                    m,
                                    "flamethrower"
                                        | "fireblast"
                                        | "firepunch"
                                        | "ember"
                                        | "flamewheel"
                                        | "sacredfire"
                                )
                            });
                            if is_eot {
                                saw_eot_phase = true;
                            }
                            events.push(CastleEvent::Thaw {
                                side: s,
                                slot,
                                is_eot,
                            });
                            continue;
                        }
                    }
                }

                // 7. Special moves: Sketch / Mimic / Transform / TypeChange / Thief / Disable / Encore / Trap / Spin / Attract
                if let Some(s) = eff_side {
                    if let Some(slot) = active_parse[s] {
                        if text.contains("をスケッチした！") {
                            if let Some(mv_id) =
                                extract_copied_move(text, &ln.bolds, "をスケッチした！", vocab)
                            {
                                events.push(CastleEvent::SketchCopy {
                                    side: s,
                                    slot,
                                    move_id: mv_id,
                                });
                            }
                            continue;
                        }
                        if text.contains("をコピーした！") || text.contains("を覚えた！") {
                            let suffix = if text.contains("をコピーした！") {
                                "をコピーした！"
                            } else {
                                "を覚えた！"
                            };
                            if let Some(mv_id) = extract_copied_move(text, &ln.bolds, suffix, vocab)
                            {
                                events.push(CastleEvent::MimicCopy {
                                    side: s,
                                    slot,
                                    move_id: mv_id,
                                });
                            }
                            continue;
                        }
                        if text.ends_with("にへんしんした！") {
                            if let Some(ts) = active_parse[1 - s] {
                                events.push(CastleEvent::Transform {
                                    side: s,
                                    slot,
                                    target_side: 1 - s,
                                    target_slot: ts,
                                });
                            }
                            continue;
                        }
                        if text.contains("タイプを自分に貼り付けた") {
                            events.push(CastleEvent::TypeChange {
                                side: s,
                                slot,
                                en_type: extract_typechange_en(text, &ln.bolds, vocab)
                                    .map(str::to_string),
                            });
                            continue;
                        }
                        if text.ends_with("を奪った！") {
                            if let Some(item_id) = extract_thief_item(text, vocab) {
                                if let Some(ts) = active_parse[1 - s] {
                                    events.push(CastleEvent::ThiefSteal {
                                        thief_side: s,
                                        thief_slot: slot,
                                        victim_side: 1 - s,
                                        victim_slot: ts,
                                        item_id,
                                    });
                                }
                            }
                            continue;
                        }
                        if text.ends_with("を封じた！") && ln.bolds.len() >= 3 {
                            if let (Some(ts), Some(mv_id)) =
                                (active_parse[1 - s], vocab.lookup_move(&ln.bolds[2]))
                            {
                                events.push(CastleEvent::DisableStart {
                                    target_side: 1 - s,
                                    target_slot: ts,
                                    move_id: mv_id.to_string(),
                                });
                            }
                            continue;
                        }
                        if text.contains("かなしばりがとけた") || text.contains("封じられていた") {
                            events.push(CastleEvent::DisableEnd { side: s, slot });
                            continue;
                        }
                    }
                }

                // T6: Encore target has attacker's ALT!
                if text.ends_with("はアンコールをうけた！") {
                    bump_trap(&mut traps_seen, "trap6_roar_encore_alt");
                    let tgt_side = cur_actor
                        .map(|a| 1 - a)
                        .or_else(|| eff_side.map(|s| 1 - s));
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active_parse[ts_side] {
                            events.push(CastleEvent::EncoreStart {
                                target_side: ts_side,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("のアンコール状態がとけた。")
                    || text.ends_with("のアンコール状態がとけた")
                {
                    saw_eot_phase = true;
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::EncoreEnd { side: s, slot });
                        }
                    }
                    continue;
                }
                if text.ends_with("はもうにげられない！") {
                    let tgt_side = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active_parse[ts_side] {
                            events.push(CastleEvent::Trapped {
                                target_side: ts_side,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("の攻撃から解放された！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::RapidSpinFree { side: s, slot });
                        }
                    }
                    continue;
                }
                if text.ends_with("はメロメロになった！") {
                    let tgt_side = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active_parse[ts_side] {
                            events.push(CastleEvent::AttractStart {
                                target_side: ts_side,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.contains("にメロメロだ！") {
                    events.push(CastleEvent::Narration {
                        text: text.to_string(),
                        is_eot_cue: false,
                    });
                    continue;
                }

                // 8. Volatiles & field effects
                if text.contains("分身をつくりだした！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::SubstituteStart { side: s, slot });
                        }
                    }
                    continue;
                }
                if text.contains("にかわって分身が攻撃を受けた！") {
                    let opp_s = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(os) = opp_s {
                        if let Some(slot) = active_parse[os] {
                            events.push(CastleEvent::SubstituteHit {
                                target_side: os,
                                target_slot: slot,
                            });
                        }
                    }
                    continue;
                }
                if text.contains("分身はきえてしまった") {
                    let opp_s = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(os) = opp_s {
                        if let Some(slot) = active_parse[os] {
                            events.push(CastleEvent::SubstituteEnd {
                                target_side: os,
                                target_slot: slot,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("はまもりの体勢にはいった！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::SingleTurn {
                                side: s,
                                slot,
                                effect: "Protect".to_string(),
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("はこらえる体勢にはいった！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::SingleTurn {
                                side: s,
                                slot,
                                effect: "Endure".to_string(),
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("は相手をみちづれにしようとしている。") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::DestinyBondArm { side: s, slot });
                        }
                    }
                    continue;
                }
                if text.ends_with("をみちづれにした！") {
                    if let Some(s) = eff_side {
                        if let (Some(slot), Some(ts)) = (active_parse[s], active_parse[1 - s]) {
                            events.push(CastleEvent::DestinyBondKo {
                                actor_side: s,
                                actor_slot: slot,
                                victim_side: 1 - s,
                                victim_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("ははりきっている！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::FocusEnergy { side: s, slot });
                        }
                    }
                    continue;
                }
                if text.ends_with("にたねをうえつけた！") {
                    let tgt_side = cur_actor.map(|a| 1 - a).or(eff_side);
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active_parse[ts_side] {
                            events.push(CastleEvent::LeechSeedStart {
                                target_side: ts_side,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("はたいりょくを削って相手にのろいをかけた！") {
                    if let Some(s) = eff_side {
                        if let Some(ts) = active_parse[1 - s] {
                            events.push(CastleEvent::CurseStart {
                                target_side: 1 - s,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("はあくむをみはじめた！") {
                    let tgt_side = cur_actor
                        .map(|a| 1 - a)
                        .or_else(|| eff_side.map(|s| 1 - s));
                    if let Some(ts_side) = tgt_side {
                        if let Some(ts) = active_parse[ts_side] {
                            events.push(CastleEvent::NightmareStart {
                                target_side: ts_side,
                                target_slot: ts,
                            });
                        }
                    }
                    continue;
                }
                if text.contains("おたがいのポケモンは") && text.contains("ターン後にほろんでしまう")
                {
                    let targets: Vec<(usize, usize)> = active_parse
                        .iter()
                        .enumerate()
                        .filter_map(|(s, slot)| slot.map(|sl| (s, sl)))
                        .collect();
                    events.push(CastleEvent::PerishSongStart { targets });
                    continue;
                }
                if let Some(cnt) = parse_perish_count(text) {
                    saw_eot_phase = true;
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::PerishCount {
                                side: s,
                                slot,
                                count: cnt,
                            });
                        }
                    }
                    continue;
                }
                if text.ends_with("はたいりょくを削ってこうげきを最大まであげた！") {
                    if let Some(s) = eff_side {
                        if let Some(slot) = active_parse[s] {
                            events.push(CastleEvent::BellyDrum { side: s, slot });
                        }
                    }
                    continue;
                }
                if text.contains("おたがいの体力をわかちあった") {
                    pain_split_seen = true;
                    events.push(CastleEvent::Narration {
                        text: text.to_string(),
                        is_eot_cue: false,
                    });
                    continue;
                }
                if text == "すべての能力が元に戻った！" {
                    events.push(CastleEvent::Haze);
                    continue;
                }

                // 9. Side conditions
                if text.ends_with("はまきびしをまいた！") {
                    if let Some(s) = eff_side {
                        events.push(CastleEvent::SideStart {
                            side: 1 - s,
                            condition: "move: Spikes".to_string(),
                        });
                    }
                    continue;
                }
                if text.ends_with("は物理攻撃に強くなった。") {
                    if let Some(s) = eff_side {
                        events.push(CastleEvent::SideStart {
                            side: s,
                            condition: "Reflect".to_string(),
                        });
                    }
                    continue;
                }
                if text.ends_with("は特殊攻撃に強くなった。") {
                    if let Some(s) = eff_side {
                        events.push(CastleEvent::SideStart {
                            side: s,
                            condition: "Light Screen".to_string(),
                        });
                    }
                    continue;
                }
                if text.contains("神秘のベールに包まれた")
                    || text.contains("しんぴのまもりに包まれた")
                    || text.contains("しんぴのヴェールにつつまれた")
                    || text.contains("しんぴのベールにつつまれた")
                {
                    if let Some(s) = eff_side {
                        events.push(CastleEvent::SideStart {
                            side: s,
                            condition: "Safeguard".to_string(),
                        });
                    }
                    continue;
                }
                if text.contains("白い霧に包まれた")
                    || text.contains("しろいきりに包まれた")
                    || text.contains("しろいきりにつつまれた")
                {
                    if let Some(s) = eff_side {
                        events.push(CastleEvent::SideStart {
                            side: s,
                            condition: "Mist".to_string(),
                        });
                    }
                    continue;
                }
                if text.contains("の効果がきれた") || text.contains("の効果がなくなった") {
                    saw_eot_phase = true;
                    if let Some(s) = eff_side {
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
                            events.push(CastleEvent::SideEnd {
                                side: s,
                                condition: c.to_string(),
                            });
                        }
                    }
                    continue;
                }

                // 10. Weather (T4)
                if text.contains("すなあらしがふきはじめた") {
                    events.push(CastleEvent::Weather {
                        kind: "Sandstorm".to_string(),
                        upkeep: false,
                    });
                    continue;
                }
                if text.contains("すなあらしがふきあれる") {
                    saw_eot_phase = true;
                    events.push(CastleEvent::Weather {
                        kind: "Sandstorm".to_string(),
                        upkeep: true,
                    });
                    continue;
                }
                if text.contains("すなあらしがおさまった") || text.contains("砂嵐はおさまった") {
                    saw_eot_phase = true;
                    events.push(CastleEvent::Weather {
                        kind: "none".to_string(),
                        upkeep: false,
                    });
                    continue;
                }
                if text.contains("大雨になった") {
                    events.push(CastleEvent::Weather {
                        kind: "RainDance".to_string(),
                        upkeep: false,
                    });
                    continue;
                }
                if text.contains("雨が降り続いている") {
                    saw_eot_phase = true;
                    events.push(CastleEvent::Weather {
                        kind: "RainDance".to_string(),
                        upkeep: true,
                    });
                    continue;
                }
                if text.contains("雨が降り止んだ") {
                    saw_eot_phase = true;
                    events.push(CastleEvent::Weather {
                        kind: "none".to_string(),
                        upkeep: false,
                    });
                    continue;
                }
                if text.contains("日差しが強くなった") {
                    events.push(CastleEvent::Weather {
                        kind: "SunnyDay".to_string(),
                        upkeep: false,
                    });
                    continue;
                }
                if text.contains("日差しが強い") {
                    saw_eot_phase = true;
                    events.push(CastleEvent::Weather {
                        kind: "SunnyDay".to_string(),
                        upkeep: true,
                    });
                    continue;
                }
                if text.contains("日差しが弱まった") {
                    saw_eot_phase = true;
                    events.push(CastleEvent::Weather {
                        kind: "none".to_string(),
                        upkeep: false,
                    });
                    continue;
                }

                // 11. Heal Bell & Major status infliction
                if text.contains("味方のすべての状態異常が回復した")
                    || text.contains("状態異常が治った")
                    || text.contains("すずの音色が響き渡った")
                {
                    if let Some(bs) = cur_actor.or(eff_side) {
                        events.push(CastleEvent::HealBell {
                            side: bs,
                            slot: active_parse[bs],
                        });
                    }
                    continue;
                }
                if let Some(s) = eff_side {
                    if let Some(slot) = active_parse[s] {
                        if text.ends_with("は眠りはじめた！") {
                            events.push(CastleEvent::StatusInflict {
                                side: s,
                                slot,
                                status: "slp".to_string(),
                                from_rest: true,
                            });
                            continue;
                        }
                        if text.ends_with("は眠ってしまった！") {
                            events.push(CastleEvent::StatusInflict {
                                side: s,
                                slot,
                                status: "slp".to_string(),
                                from_rest: false,
                            });
                            continue;
                        }
                        if text.ends_with("は猛毒におかされた！") || text.ends_with("は猛毒をあびた！")
                        {
                            events.push(CastleEvent::StatusInflict {
                                side: s,
                                slot,
                                status: "tox".to_string(),
                                from_rest: false,
                            });
                            continue;
                        }
                        if text.ends_with("は毒におかされた！")
                            || text.ends_with("は毒をあびた！")
                            || text.ends_with("はどくをあびた！")
                            || text.ends_with("は毒をうけた！")
                        {
                            events.push(CastleEvent::StatusInflict {
                                side: s,
                                slot,
                                status: "psn".to_string(),
                                from_rest: false,
                            });
                            continue;
                        }
                        if text.ends_with("は火傷をおった！") {
                            events.push(CastleEvent::StatusInflict {
                                side: s,
                                slot,
                                status: "brn".to_string(),
                                from_rest: false,
                            });
                            continue;
                        }
                        if text.ends_with("は麻痺した！") {
                            events.push(CastleEvent::StatusInflict {
                                side: s,
                                slot,
                                status: "par".to_string(),
                                from_rest: false,
                            });
                            continue;
                        }
                        if text.ends_with("はこおりづけになった！") {
                            events.push(CastleEvent::StatusInflict {
                                side: s,
                                slot,
                                status: "frz".to_string(),
                                from_rest: false,
                            });
                            continue;
                        }
                    }
                }

                // 12. Leftovers & Berry consumption
                if text.contains("たべのこしでＨＰを回復") || text.contains("たべのこしでHPを回復")
                {
                    saw_eot_phase = true;
                    events.push(CastleEvent::Narration {
                        text: text.to_string(),
                        is_eot_cue: true,
                    });
                    continue;
                }
                if let Some(s) = eff_side {
                    if let Some(slot) = active_parse[s] {
                        if let Some((berry_id, cure)) = parse_berry_line(
                            text,
                            &ln.bolds,
                            cur_actor,
                            s,
                            cur_move_id.as_deref(),
                            vocab,
                        ) {
                            events.push(CastleEvent::BerryConsume {
                                side: s,
                                slot,
                                item_id: berry_id,
                                cure,
                            });
                            continue;
                        }
                    }
                }

                // 13. Boosts / Unboosts / Confusion start / Stat cap
                if let Some(s) = eff_side {
                    if let Some(slot) = active_parse[s] {
                        if let Some(ev) = parse_boost_or_confusion(text, &ln.bolds, s, slot, vocab) {
                            events.push(ev);
                            continue;
                        }
                        if text.ends_with("はもうあがらない") || text.ends_with("はもうさがらない") {
                            events.push(CastleEvent::Narration {
                                text: text.to_string(),
                                is_eot_cue: false,
                            });
                            continue;
                        }
                    }
                }

                // 14. Faint line
                if let Some(sp_raw) = text.strip_suffix("は倒れた。。") {
                    if let Some(s) = eff_side {
                        if let Some(slot) =
                            find_roster_slot(&rosters[s], sp_raw, vocab).or(active_parse[s])
                        {
                            events.push(CastleEvent::Faint { side: s, slot });
                        }
                    }
                    continue;
                }

                // 15. HP Change line: `<Sp>の HP A→ B`
                if let Some((hp_sp_raw, old_hp, new_hp)) = parse_hp_change_line(text) {
                    // T3: Present heal has reversed arrow (new -> old) inside the attacker's `<P>` block!
                    if let Some(actor) = cur_actor {
                        if cur_move_id.as_deref() == Some("present")
                            && li > 0
                            && block_first.contains("プレゼント")
                        {
                            bump_trap(&mut traps_seen, "trap3_present_reversed_heal");
                            let tgt_side = 1 - actor;
                            if let Some(slot) =
                                find_roster_slot(&rosters[tgt_side], &hp_sp_raw, vocab)
                                    .or(active_parse[tgt_side])
                            {
                                let (real_old, real_new) = (new_hp, old_hp);
                                events.push(CastleEvent::HpChange {
                                    side: tgt_side,
                                    slot,
                                    old_hp: real_old,
                                    raw_new_hp: real_new,
                                    effective_new_hp: real_new,
                                    kind: HpChangeKind::Heal(HealSource::Present),
                                    move_context: cur_move_id.clone(),
                                    actor_side: cur_actor,
                                    focus_band_survived: false,
                                    final_boom_ko: false,
                                });
                            }
                            hp_idx_in_block += 1;
                            continue;
                        }
                    }

                    // T11: Resolve owning side for Pain Split & Leech Seed dual-HP blocks!
                    let mut hp_side = if pain_split_seen {
                        cur_actor.map(|a| if hp_idx_in_block == 0 { a } else { 1 - a })
                    } else if is_leech_block {
                        eff_side.map(|s| if hp_idx_in_block == 0 { s } else { 1 - s })
                    } else {
                        eff_side
                    };
                    if !pain_split_seen && !is_leech_block {
                        if let Some(s) = hp_side {
                            let active_matches = active_parse[s]
                                .and_then(|sl| {
                                    vocab
                                        .lookup_species(&hp_sp_raw)
                                        .map(|id| rosters[s][sl].species_id == id)
                                })
                                .unwrap_or(false);
                            if !active_matches {
                                let other = 1 - s;
                                let other_matches = active_parse[other]
                                    .and_then(|sl| {
                                        vocab
                                            .lookup_species(&hp_sp_raw)
                                            .map(|id| rosters[other][sl].species_id == id)
                                    })
                                    .unwrap_or(false);
                                if other_matches {
                                    hp_side = Some(other);
                                }
                            }
                        }
                    }

                    if let Some(s) = hp_side {
                        if let Some(slot) =
                            find_roster_slot(&rosters[s], &hp_sp_raw, vocab).or(active_parse[s])
                        {
                            let kind = if pain_split_seen {
                                HpChangeKind::PainSplit
                            } else if new_hp > old_hp {
                                let src = if prev_text.contains("たべのこし") {
                                    HealSource::Leftovers
                                } else if prev_text.contains("おうごんのみ") {
                                    HealSource::GoldBerry
                                } else if prev_text.contains("きのみジュース")
                                    || prev_text.contains("きのみジュ−ス")
                                {
                                    HealSource::BerryJuice
                                } else if prev_text.contains("きのみで") {
                                    HealSource::Berry
                                } else if is_leech_block {
                                    HealSource::Drain
                                } else if prev_text.contains("眠りはじめた")
                                    || cur_move_id.as_deref() == Some("rest")
                                {
                                    HealSource::Rest
                                } else {
                                    HealSource::Move
                                };
                                HpChangeKind::Heal(src)
                            } else {
                                let is_conf_hit = pending_confusion_self_hit == Some(s)
                                    || prev_text.contains("わけもわからず自分を攻撃した");
                                if pending_confusion_self_hit == Some(s) {
                                    pending_confusion_self_hit = None;
                                }
                                let src = if prev_text.contains("毒のダメージ") {
                                    DamageSource::Poison
                                } else if prev_text.contains("火傷のダメージ") {
                                    DamageSource::Burn
                                } else if is_conf_hit {
                                    DamageSource::Confusion
                                } else if prev_text.contains("まきびしのダメージ") {
                                    DamageSource::Spikes
                                } else if prev_text.contains("すなあらしのダメージ") {
                                    saw_eot_phase = true;
                                    DamageSource::Sandstorm
                                } else if prev_text.contains("はのろわれている") {
                                    DamageSource::Curse
                                } else if prev_text.contains("はあくむにうなされている") {
                                    DamageSource::Nightmare
                                } else if is_leech_block {
                                    DamageSource::LeechSeed
                                } else if prev_text.contains("攻撃の反動をうけた") {
                                    DamageSource::Recoil
                                } else if prev_text.contains("いきおいあまって") {
                                    DamageSource::HighJumpKick
                                } else if prev_text.contains("分身をつくりだした") {
                                    DamageSource::Substitute
                                } else if prev_text.contains("たいりょくを削ってこうげきを最大まであげた") {
                                    DamageSource::BellyDrum
                                } else if prev_text.contains("たいりょくを削って相手にのろいをかけた") {
                                    DamageSource::Curse
                                } else if is_bind_damage_cue(prev_text) {
                                    DamageSource::Bind
                                } else {
                                    DamageSource::Attack
                                };
                                HpChangeKind::Damage(src)
                            };

                            events.push(CastleEvent::HpChange {
                                side: s,
                                slot,
                                old_hp,
                                raw_new_hp: new_hp,
                                effective_new_hp: new_hp,
                                kind,
                                move_context: cur_move_id.clone(),
                                actor_side: cur_actor,
                                focus_band_survived: false,
                                final_boom_ko: false,
                            });
                        }
                    }
                    hp_idx_in_block += 1;
                    continue;
                }

                // 16. Harmless narration & Bind activation cue
                if is_harmless_narration(text) {
                    if let (Some(a), Some(mv)) = (cur_actor, cur_move_id.as_deref()) {
                        if is_bind_move_id(mv) && is_bind_damage_cue(text) {
                            if let (Some(aslot), Some(tslot)) =
                                (active_parse[a], active_parse[1 - a])
                            {
                                events.push(CastleEvent::BindActivate {
                                    target_side: 1 - a,
                                    target_slot: tslot,
                                    actor_side: a,
                                    actor_slot: aslot,
                                    move_id: mv.to_string(),
                                });
                                continue;
                            }
                        }
                    }
                    events.push(CastleEvent::Narration {
                        text: text.to_string(),
                        is_eot_cue: false,
                    });
                    continue;
                }

                // Anything unrecognized is explicitly tracked.
                unknown_lines.push(text.to_string());
                events.push(CastleEvent::Unknown {
                    text: text.to_string(),
                });
            }
        }

        // Named T14 pass: fold explicit `MoveDecl` immediately followed by matching `TwoTurnCharge`
        // into a single `TwoTurnCharge { emit_move: true }` so the emitted `|move|` always carries `|[still]`.
        fold_explicit_two_turn_charges(&mut events);

        // Named T1 pass on resolved events!
        resolve_t1_focus_band_and_final_boom(&mut events, is_last, has_win_banner, &mut traps_seen);

        all_turn_events.push(TurnEvents {
            turn: t_idx as u16,
            events,
            saw_eot_phase,
        });
    }

    // Stage 3: Deterministic Canonical Protocol Emission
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
            .map(|m| vocab.legal_hp_bounds(&m.species_id, m.level))
            .collect()
    });

    for (known, side_max) in opts.known_max_hp.iter().zip(max_hp.iter_mut()) {
        for (&slot, &mhp) in known {
            if slot < side_max.len() && mhp > 0 {
                side_max[slot] = Some(mhp);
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

    let flush_hyperbeam = |pending: &mut Option<(usize, usize)>,
                           active: &[Option<usize>; 2],
                           fainted: &[Vec<bool>; 2],
                           rosters: &[Vec<PreviewMon>; 2],
                           lines: &mut Vec<String>| {
        if let Some((hs, hslot)) = pending.take() {
            if active[hs] == Some(hslot) && !fainted[hs][hslot] {
                let ident = format_ident(hs, &rosters[hs][hslot]);
                lines.push(format!("|-mustrecharge|{ident}"));
            }
        }
    };

    for te in &all_turn_events {
        if te.turn == 0 {
            for ev in &te.events {
                match ev {
                    CastleEvent::Switch { side, slot } => {
                        active[*side] = Some(*slot);
                        appeared[*side][*slot] = true;
                        let mon = &rosters[*side][*slot];
                        let ident = format_ident(*side, mon);
                        let det = format_details(mon);
                        let hp_str =
                            format_switch_hp(*side, *slot, &cur_hp, &max_hp, &status_wire);
                        lines.push(format!("|switch|{ident}|{det}|{hp_str}"));
                    }
                    CastleEvent::BerserkGene { side, slot } => {
                        item_override[*side][*slot] = Some(String::new());
                        let ident = format_ident(*side, &rosters[*side][*slot]);
                        lines.push(format!("|-enditem|{ident}|Berserk Gene"));
                    }
                    CastleEvent::ConfusionStart { side, slot } => {
                        let ident = format_ident(*side, &rosters[*side][*slot]);
                        lines.push(format!("|-start|{ident}|confusion"));
                    }
                    CastleEvent::Boost {
                        side,
                        slot,
                        stat,
                        delta,
                    } => {
                        let ident = format_ident(*side, &rosters[*side][*slot]);
                        if *delta >= 0 {
                            lines.push(format!("|-boost|{ident}|{stat}|{}", *delta));
                        } else {
                            lines.push(format!("|-unboost|{ident}|{stat}|{}", delta.abs()));
                        }
                    }
                    _ => {}
                }
            }
            lines.push("|turn|1".to_string());
            continue;
        }

        let is_last = te.turn as usize == n_turns;
        let mut pending_hyperbeam: Option<(usize, usize)> = None;

        for ev in &te.events {
            match ev {
                CastleEvent::Switch { side, slot } => {
                    flush_hyperbeam(
                        &mut pending_hyperbeam,
                        &active,
                        &fainted,
                        &rosters,
                        &mut lines,
                    );
                    if let Some(prev_slot) = active[*side] {
                        if status_wire[*side][prev_slot] == "tox" {
                            status_wire[*side][prev_slot] = "psn";
                        }
                    }
                    active[*side] = Some(*slot);
                    appeared[*side][*slot] = true;
                    let mon = &rosters[*side][*slot];
                    let ident = format_ident(*side, mon);
                    let det = format_details(mon);
                    let hp_str = format_switch_hp(*side, *slot, &cur_hp, &max_hp, &status_wire);
                    lines.push(format!("|switch|{ident}|{det}|{hp_str}"));
                    if hp_str.is_empty() && !status_wire[*side][*slot].is_empty() {
                        lines.push(format!(
                            "|-status|{ident}|{}|[silent]",
                            status_wire[*side][*slot]
                        ));
                    }
                }
                CastleEvent::Drag { side, slot } => {
                    if let Some(prev_slot) = active[*side] {
                        if status_wire[*side][prev_slot] == "tox" {
                            status_wire[*side][prev_slot] = "psn";
                        }
                    }
                    active[*side] = Some(*slot);
                    appeared[*side][*slot] = true;
                    let mon = &rosters[*side][*slot];
                    let ident = format_ident(*side, mon);
                    let det = format_details(mon);
                    let hp_str = format_switch_hp(*side, *slot, &cur_hp, &max_hp, &status_wire);
                    lines.push(format!("|drag|{ident}|{det}|{hp_str}"));
                    if hp_str.is_empty() && !status_wire[*side][*slot].is_empty() {
                        lines.push(format!(
                            "|-status|{ident}|{}|[silent]",
                            status_wire[*side][*slot]
                        ));
                    }
                }
                CastleEvent::BerserkGene { side, slot } => {
                    item_override[*side][*slot] = Some(String::new());
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-enditem|{ident}|Berserk Gene"));
                }
                CastleEvent::MoveDecl {
                    side,
                    slot,
                    move_id,
                    caller,
                } => {
                    flush_hyperbeam(
                        &mut pending_hyperbeam,
                        &active,
                        &fainted,
                        &rosters,
                        &mut lines,
                    );
                    active[*side] = Some(*slot);
                    appeared[*side][*slot] = true;
                    let actor = format_ident(*side, &rosters[*side][*slot]);
                    let tgt = if vocab.move_targets_self(move_id, &rosters[*side][*slot].species_id)
                    {
                        actor.clone()
                    } else {
                        active[1 - *side]
                            .map(|ts| format_ident(1 - *side, &rosters[1 - *side][ts]))
                            .unwrap_or_else(|| actor.clone())
                    };
                    let mv_display = vocab.move_display(move_id);
                    if let Some(c) = caller {
                        lines.push(format!("|move|{actor}|{mv_display}|{tgt}|[from] move: {c}"));
                    } else {
                        lines.push(format!("|move|{actor}|{mv_display}|{tgt}"));
                    }
                    if move_id == "hyperbeam" {
                        pending_hyperbeam = Some((*side, *slot));
                    }
                }
                CastleEvent::TwoTurnCharge {
                    side,
                    slot,
                    move_id,
                    caller,
                    emit_move,
                } => {
                    flush_hyperbeam(
                        &mut pending_hyperbeam,
                        &active,
                        &fainted,
                        &rosters,
                        &mut lines,
                    );
                    let actor = format_ident(*side, &rosters[*side][*slot]);
                    let tgt = active[1 - *side]
                        .map(|ts| format_ident(1 - *side, &rosters[1 - *side][ts]))
                        .unwrap_or_else(|| actor.clone());
                    let mv_display = vocab.move_display(move_id);
                    if let Some(c) = caller {
                        lines.push(format!(
                            "|move|{actor}|{mv_display}|{tgt}|[from] move: {c}|[still]"
                        ));
                    } else if *emit_move {
                        lines.push(format!("|move|{actor}|{mv_display}|{tgt}|[still]"));
                    }
                    lines.push(format!("|-prepare|{actor}|{mv_display}"));
                }
                CastleEvent::Crit {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-crit|{tgt}"));
                }
                CastleEvent::SuperEffective {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-supereffective|{tgt}"));
                }
                CastleEvent::Resisted {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-resisted|{tgt}"));
                }
                CastleEvent::Immune {
                    target_side,
                    target_slot,
                } => {
                    pending_hyperbeam = None;
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-immune|{tgt}"));
                }
                CastleEvent::Ohko => {
                    lines.push("|-ohko|".to_string());
                }
                CastleEvent::Miss {
                    actor_side,
                    actor_slot,
                    target_side,
                    target_slot,
                } => {
                    pending_hyperbeam = None;
                    let actor = format_ident(*actor_side, &rosters[*actor_side][*actor_slot]);
                    let tgt = match (target_side, target_slot) {
                        (Some(ts), Some(tsl)) => format_ident(*ts, &rosters[*ts][*tsl]),
                        _ => String::new(),
                    };
                    lines.push(format!("|-miss|{actor}|{tgt}"));
                }
                CastleEvent::Fail {
                    actor_side,
                    actor_slot,
                } => {
                    pending_hyperbeam = None;
                    let actor = format_ident(*actor_side, &rosters[*actor_side][*actor_slot]);
                    lines.push(format!("|-fail|{actor}"));
                }
                CastleEvent::ProtectBlock {
                    target_side,
                    target_slot,
                } => {
                    pending_hyperbeam = None;
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-activate|{tgt}|Protect"));
                }
                CastleEvent::EndureTrigger {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-activate|{tgt}|move: Endure"));
                }
                CastleEvent::Cant { side, slot, reason } => {
                    flush_hyperbeam(
                        &mut pending_hyperbeam,
                        &active,
                        &fainted,
                        &rosters,
                        &mut lines,
                    );
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|cant|{ident}|{reason}"));
                }
                CastleEvent::ConfusionActivate { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-activate|{ident}|confusion"));
                }
                CastleEvent::ConfusionStart { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-start|{ident}|confusion"));
                }
                CastleEvent::ConfusionEnd { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-end|{ident}|confusion"));
                }
                CastleEvent::Wake { side, slot } => {
                    status_wire[*side][*slot] = "";
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-curestatus|{ident}|slp"));
                }
                CastleEvent::Thaw { side, slot, .. } => {
                    status_wire[*side][*slot] = "";
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-curestatus|{ident}|frz"));
                }
                CastleEvent::SketchCopy {
                    side,
                    slot,
                    move_id,
                } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!(
                        "|-activate|{ident}|move: Sketch|{}",
                        vocab.move_display(move_id)
                    ));
                }
                CastleEvent::MimicCopy {
                    side,
                    slot,
                    move_id,
                } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!(
                        "|-activate|{ident}|move: Mimic|{}",
                        vocab.move_display(move_id)
                    ));
                }
                CastleEvent::Transform {
                    side,
                    slot,
                    target_side,
                    target_slot,
                } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-transform|{ident}|{tgt}"));
                }
                CastleEvent::TypeChange {
                    side,
                    slot,
                    en_type,
                } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    if let Some(ty) = en_type {
                        lines.push(format!("|-start|{ident}|typechange|{ty}"));
                    } else {
                        lines.push(format!("|-start|{ident}|typechange"));
                    }
                }
                CastleEvent::ThiefSteal {
                    thief_side,
                    thief_slot,
                    victim_side,
                    victim_slot,
                    item_id,
                } => {
                    item_override[*thief_side][*thief_slot] = Some(item_id.clone());
                    item_override[*victim_side][*victim_slot] = Some(String::new());
                    let thief = format_ident(*thief_side, &rosters[*thief_side][*thief_slot]);
                    let victim = format_ident(*victim_side, &rosters[*victim_side][*victim_slot]);
                    lines.push(format!(
                        "|-item|{thief}|{}|[from] move: Thief|[of] {victim}",
                        vocab.item_display(item_id)
                    ));
                }
                CastleEvent::DisableStart {
                    target_side,
                    target_slot,
                    move_id,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!(
                        "|-start|{tgt}|Disable|{}",
                        vocab.move_display(move_id)
                    ));
                }
                CastleEvent::DisableEnd { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-end|{ident}|Disable"));
                }
                CastleEvent::EncoreStart {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-start|{tgt}|Encore"));
                }
                CastleEvent::EncoreEnd { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-end|{ident}|Encore"));
                }
                CastleEvent::Trapped {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-activate|{tgt}|trapped"));
                }
                CastleEvent::RapidSpinFree { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    let side_tag = if *side == 0 { "p1" } else { "p2" };
                    lines.push(format!("|-sideend|{side_tag}|Spikes"));
                    lines.push(format!("|-end|{ident}|Leech Seed"));
                    lines.push(format!("|-end|{ident}|Bind"));
                }
                CastleEvent::AttractStart {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-start|{tgt}|Attract"));
                }
                CastleEvent::SubstituteStart { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-start|{ident}|Substitute"));
                }
                CastleEvent::SubstituteHit {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-activate|{tgt}|Substitute|[damage]"));
                }
                CastleEvent::SubstituteEnd {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-end|{tgt}|Substitute"));
                }
                CastleEvent::SingleTurn { side, slot, effect } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-singleturn|{ident}|{effect}"));
                }
                CastleEvent::DestinyBondArm { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-singlemove|{ident}|Destiny Bond"));
                }
                CastleEvent::DestinyBondKo {
                    actor_side,
                    actor_slot,
                    victim_side,
                    victim_slot,
                } => {
                    let actor = format_ident(*actor_side, &rosters[*actor_side][*actor_slot]);
                    lines.push(format!("|-activate|{actor}|move: Destiny Bond"));
                    cur_hp[*victim_side][*victim_slot] = Some(0);
                }
                CastleEvent::FocusEnergy { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-start|{ident}|move: Focus Energy"));
                }
                CastleEvent::LeechSeedStart {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-start|{tgt}|move: Leech Seed"));
                }
                CastleEvent::CurseStart {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-start|{tgt}|Curse"));
                }
                CastleEvent::NightmareStart {
                    target_side,
                    target_slot,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    lines.push(format!("|-start|{tgt}|Nightmare"));
                }
                CastleEvent::PerishSongStart { targets } => {
                    for &(s, slot) in targets {
                        let ident = format_ident(s, &rosters[s][slot]);
                        lines.push(format!("|-start|{ident}|perish3"));
                    }
                }
                CastleEvent::PerishCount { side, slot, count } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-start|{ident}|perish{count}"));
                }
                CastleEvent::BellyDrum { side, slot } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|-boost|{ident}|atk|12"));
                }
                CastleEvent::Haze => {
                    lines.push("|-clearallboost|".to_string());
                }
                CastleEvent::SideStart { side, condition } => {
                    let tag = if *side == 0 { "p1" } else { "p2" };
                    lines.push(format!("|-sidestart|{tag}|{condition}"));
                }
                CastleEvent::SideEnd { side, condition } => {
                    let tag = if *side == 0 { "p1" } else { "p2" };
                    lines.push(format!("|-sideend|{tag}|{condition}"));
                }
                CastleEvent::Weather { kind, upkeep } => {
                    if *upkeep {
                        lines.push(format!("|-weather|{kind}|[upkeep]"));
                    } else {
                        lines.push(format!("|-weather|{kind}"));
                    }
                }
                CastleEvent::HealBell { side, slot } => {
                    status_wire[*side].fill("");
                    let ident = slot
                        .map(|sl| format_ident(*side, &rosters[*side][sl]))
                        .unwrap_or_else(|| {
                            if *side == 0 {
                                "p1: P1".to_string()
                            } else {
                                "p2: P2".to_string()
                            }
                        });
                    lines.push(format!("|-cureteam|{ident}|[from] move: Heal Bell"));
                }
                CastleEvent::StatusInflict {
                    side,
                    slot,
                    status,
                    from_rest,
                } => {
                    let wire_st: &'static str = match status.as_str() {
                        "slp" => "slp",
                        "tox" => "tox",
                        "psn" => "psn",
                        "brn" => "brn",
                        "par" => "par",
                        "frz" => "frz",
                        _ => "",
                    };
                    status_wire[*side][*slot] = wire_st;
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    if *from_rest {
                        lines.push(format!("|-status|{ident}|{wire_st}|[from] move: Rest"));
                    } else {
                        lines.push(format!("|-status|{ident}|{wire_st}"));
                    }
                }
                CastleEvent::BerryConsume {
                    side,
                    slot,
                    item_id,
                    cure,
                } => {
                    item_override[*side][*slot] = Some(String::new());
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!(
                        "|-enditem|{ident}|{}",
                        vocab.item_display(item_id)
                    ));
                    match cure {
                        BerryCureKind::Confusion => {
                            lines.push(format!("|-end|{ident}|confusion"));
                        }
                        BerryCureKind::Status { status } => {
                            status_wire[*side][*slot] = "";
                            lines.push(format!("|-curestatus|{ident}|{status}"));
                        }
                        BerryCureKind::Hp => {}
                        BerryCureKind::Pp { move_id } => {
                            if let Some(mid) = move_id {
                                lines.push(format!(
                                    "|-activate|{ident}|item: Mystery Berry|{}",
                                    vocab.move_display(mid)
                                ));
                            }
                        }
                    }
                }
                CastleEvent::Boost {
                    side,
                    slot,
                    stat,
                    delta,
                } => {
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    if *delta >= 0 {
                        lines.push(format!("|-boost|{ident}|{stat}|{}", *delta));
                    } else {
                        lines.push(format!("|-unboost|{ident}|{stat}|{}", delta.abs()));
                    }
                }
                CastleEvent::BindActivate {
                    target_side,
                    target_slot,
                    actor_side,
                    actor_slot,
                    move_id,
                } => {
                    let tgt = format_ident(*target_side, &rosters[*target_side][*target_slot]);
                    let actor = format_ident(*actor_side, &rosters[*actor_side][*actor_slot]);
                    lines.push(format!(
                        "|-activate|{tgt}|move: {}|[of] {actor}",
                        vocab.move_display(move_id)
                    ));
                }
                CastleEvent::Faint { side, slot } => {
                    if pending_hyperbeam == Some((*side, *slot)) {
                        pending_hyperbeam = None;
                    }
                    fainted[*side][*slot] = true;
                    cur_hp[*side][*slot] = Some(0);
                    status_wire[*side][*slot] = "";
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    lines.push(format!("|faint|{ident}"));
                }
                CastleEvent::HpChange {
                    side,
                    slot,
                    old_hp,
                    effective_new_hp,
                    kind,
                    ..
                } => {
                    let is_rest_heal = matches!(kind, HpChangeKind::Heal(HealSource::Rest));
                    let first_hp = cur_hp[*side][*slot].is_none();
                    let mhp = maybe_confirm_max_hp(
                        &mut max_hp[*side][*slot],
                        first_hp,
                        has_turn_zero,
                        *old_hp,
                        *effective_new_hp,
                        is_rest_heal,
                        hp_bounds[*side][*slot],
                    );
                    cur_hp[*side][*slot] = Some(*effective_new_hp);
                    let ident = format_ident(*side, &rosters[*side][*slot]);
                    let hp_token = format_hp_token(*effective_new_hp, mhp, status_wire[*side][*slot]);

                    match kind {
                        HpChangeKind::PainSplit => {
                            lines.push(format!(
                                "|-sethp|{ident}|{hp_token}|[from] move: Pain Split"
                            ));
                        }
                        HpChangeKind::Heal(src) => {
                            let from_tag = match src {
                                HealSource::Leftovers => "|[from] item: Leftovers",
                                HealSource::GoldBerry => "|[from] item: Gold Berry",
                                HealSource::BerryJuice => "|[from] item: Berry Juice",
                                HealSource::Berry => "|[from] item: Berry",
                                HealSource::Drain => "|[from] drain",
                                HealSource::Rest => "|[from] move: Rest",
                                HealSource::Present | HealSource::Move => "",
                            };
                            lines.push(format!("|-heal|{ident}|{hp_token}{from_tag}"));
                        }
                        HpChangeKind::Damage(src) => {
                            let from_tag = match src {
                                DamageSource::Attack => "",
                                DamageSource::Poison => "|[from] psn",
                                DamageSource::Burn => "|[from] brn",
                                DamageSource::Confusion => "|[from] confusion",
                                DamageSource::Spikes => "|[from] Spikes",
                                DamageSource::Sandstorm => "|[from] Sandstorm",
                                DamageSource::Curse => "|[from] Curse",
                                DamageSource::Nightmare => "|[from] Nightmare",
                                DamageSource::LeechSeed => "|[from] Leech Seed",
                                DamageSource::Recoil => "|[from] Recoil",
                                DamageSource::HighJumpKick => "|[from] highjumpkick",
                                DamageSource::Substitute => "|[from] move: Substitute",
                                DamageSource::BellyDrum => "|[from] move: Belly Drum",
                                DamageSource::Bind => "|[from] move: Bind|[partiallytrapped]",
                            };
                            lines.push(format!("|-damage|{ident}|{hp_token}{from_tag}"));
                        }
                    }
                }
                CastleEvent::Narration { .. } | CastleEvent::Unknown { .. } => {}
            }
        }

        flush_hyperbeam(
            &mut pending_hyperbeam,
            &active,
            &fainted,
            &rosters,
            &mut lines,
        );

        if !is_last || opts.emit_next_turn_on_tail {
            lines.push("|upkeep".to_string());
            lines.push(format!("|turn|{}", te.turn + 1));
        } else if te.saw_eot_phase {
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

    Ok(LlogState {
        players,
        rosters,
        opening_leads,
        lines,
        turns_seen: n_turns as u16,
        active_slot: active,
        appeared,
        last_hp,
        last_cur_hp: cur_hp,
        fainted,
        item_override,
        outcome_banner,
        post_win_truncated,
        traps_seen,
        turns: all_turn_events,
        unknown_lines,
    })
}

// ---------------------------------------------------------------------------
// Pure Incremental Sync Verification (`sync_llog`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlogCursor {
    pub players: [String; 2],
    pub rosters: [Vec<PreviewMon>; 2],
    pub opening_leads: [Option<usize>; 2],
    pub emitted_lines: Vec<String>,
    pub turns_seen: u16,
}

impl LlogCursor {
    pub fn from_preview(preview: &PreviewRoster) -> Self {
        Self {
            players: [preview.p1_name.clone(), preview.p2_name.clone()],
            rosters: [preview.p1_mons.clone(), preview.p2_mons.clone()],
            opening_leads: [None, None],
            emitted_lines: preview_protocol_lines(preview),
            turns_seen: 0,
        }
    }

    pub fn from_llog(state: &LlogState) -> Self {
        Self {
            players: state.players.clone(),
            rosters: state.rosters.clone(),
            opening_leads: state.opening_leads,
            emitted_lines: state.lines.clone(),
            turns_seen: state.turns_seen,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlogSync {
    pub delta_lines: Vec<String>,
    pub rebuilt: bool,
    pub next_cursor: LlogCursor,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum SyncError {
    IdentityMismatch(String),
    StaleForForm {
        llog_turns: u16,
        min_required: u16,
    },
    Shrunk {
        prev_turns: u16,
        next_turns: u16,
        prev_lines: usize,
        next_lines: usize,
    },
}

impl fmt::Display for SyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdentityMismatch(msg) => write!(f, "LLOG identity mismatch: {msg}"),
            Self::StaleForForm {
                llog_turns,
                min_required,
            } => write!(
                f,
                "LLOG is stale for battle form (turns_seen={llog_turns} < required={min_required})"
            ),
            Self::Shrunk {
                prev_turns,
                next_turns,
                prev_lines,
                next_lines,
            } => write!(
                f,
                "LLOG shrunk (turns {prev_turns}->{next_turns}, lines {prev_lines}->{next_lines})"
            ),
        }
    }
}

impl std::error::Error for SyncError {}

fn rosters_match(a: &[PreviewMon], b: &[PreviewMon]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.species_id == y.species_id && x.level == y.level)
}

/// Pure incremental sync check: validates identity (trainer names + rosters + opening leads),
/// form turn freshness (`NOW`), non-shrinking monotonicity, and extracts prefix delta.
pub fn sync_llog(
    cursor: &LlogCursor,
    next: &LlogState,
    form: &TurnForm,
) -> Result<LlogSync, SyncError> {
    if cursor.players[0].trim() != next.players[0].trim()
        || cursor.players[1].trim() != next.players[1].trim()
    {
        return Err(SyncError::IdentityMismatch(format!(
            "players {:?} vs {:?}",
            cursor.players, next.players
        )));
    }
    if !rosters_match(&cursor.rosters[0], &next.rosters[0])
        || !rosters_match(&cursor.rosters[1], &next.rosters[1])
    {
        return Err(SyncError::IdentityMismatch("rosters differ".to_string()));
    }
    for s in 0..2 {
        if let (Some(prev_lead), Some(next_lead)) = (cursor.opening_leads[s], next.opening_leads[s])
        {
            if prev_lead != next_lead {
                return Err(SyncError::IdentityMismatch(format!(
                    "side {s} opening lead changed ({prev_lead} -> {next_lead})"
                )));
            }
        }
    }

    let form_now = form.now_token.trim().parse::<u16>().unwrap_or(0);
    let min_required = form_now + u16::from(form.phase.is_force_switch());
    if next.turns_seen < min_required {
        return Err(SyncError::StaleForForm {
            llog_turns: next.turns_seen,
            min_required,
        });
    }

    if next.turns_seen < cursor.turns_seen || next.lines.len() < cursor.emitted_lines.len() {
        return Err(SyncError::Shrunk {
            prev_turns: cursor.turns_seen,
            next_turns: next.turns_seen,
            prev_lines: cursor.emitted_lines.len(),
            next_lines: next.lines.len(),
        });
    }

    let can_append = next.lines.starts_with(&cursor.emitted_lines);
    let (delta_lines, rebuilt) = if can_append {
        (next.lines[cursor.emitted_lines.len()..].to_vec(), false)
    } else {
        (next.lines.clone(), true)
    };

    let merged_leads = [
        cursor.opening_leads[0].or(next.opening_leads[0]),
        cursor.opening_leads[1].or(next.opening_leads[1]),
    ];

    Ok(LlogSync {
        delta_lines,
        rebuilt,
        next_cursor: LlogCursor {
            players: next.players.clone(),
            rosters: next.rosters.clone(),
            opening_leads: merged_leads,
            emitted_lines: next.lines.clone(),
            turns_seen: next.turns_seen,
        },
    })
}
