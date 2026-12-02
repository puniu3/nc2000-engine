//! Event-driven Japanese LLOG parser for Gym Leader's Castle (`PS.cgi?ACTION=LLOG`)
//! plus exact Gen 2 MaxHP / Hidden Power DV inference.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::toid;
use regex::Regex;
use serde::Serialize;

use crate::assets::{i18n_ja, raw_dex_json};
use crate::castle::html::{jp_dict, norm_jp, strip_html_tags, PreviewMonInfo};

#[allow(dead_code)]
const HP_DVS_BY_TYPE: [(&str, u32, u32); 16] = [
    ("bug", 13, 13),
    ("dark", 15, 15),
    ("dragon", 15, 14),
    ("electric", 14, 15),
    ("fighting", 12, 12),
    ("fire", 14, 12),
    ("flying", 12, 13),
    ("ghost", 13, 14),
    ("grass", 14, 14),
    ("ground", 12, 15),
    ("ice", 15, 13),
    ("poison", 12, 14),
    ("psychic", 15, 12),
    ("rock", 13, 12),
    ("steel", 13, 15),
    ("water", 14, 13),
];

/// Compute exact Gen 2 MaxHP for a `PokemonSet` at `level_override` (or `set.level`).
#[allow(dead_code)]
pub fn calc_set_max_hp(set: &PokemonSet, level_override: Option<u8>) -> Option<i32> {
    let sp_id = toid(&set.species);
    let base_hp = raw_dex_json()
        .get("species")
        .and_then(|m| m.get(&sp_id))
        .and_then(|s| s.get("baseStats"))
        .and_then(|b| b.get("hp"))
        .and_then(|v| v.as_u64())? as u32;
    let level = level_override.unwrap_or(set.level).max(1) as u32;

    let (mut atk, mut def, mut spe, mut spc) = (15u32, 15u32, 15u32, 15u32);
    for m in &set.moves {
        let mid = toid(m);
        if let Some(hp_t) = mid.strip_prefix("hiddenpower") {
            if let Some(&(_, a, d)) = HP_DVS_BY_TYPE.iter().find(|&&(t, _, _)| t == hp_t) {
                atk = a;
                def = d;
            }
        }
    }
    if let Some(ivs) = &set.ivs {
        if let Some(&v) = ivs.get("atk") {
            atk = (v as u32) / 2;
        }
        if let Some(&v) = ivs.get("def") {
            def = (v as u32) / 2;
        }
        if let Some(&v) = ivs.get("spe") {
            spe = (v as u32) / 2;
        }
        if let Some(&v) = ivs.get("spa") {
            spc = (v as u32) / 2;
        }
    }
    let mut hp_dv = ((atk & 1) << 3) | ((def & 1) << 2) | ((spe & 1) << 1) | (spc & 1);
    if let Some(ivs) = &set.ivs {
        if let Some(&v) = ivs.get("hp") {
            hp_dv = (v as u32) / 2;
        }
    }
    let ev_hp = set
        .evs
        .as_ref()
        .and_then(|e| e.get("hp"))
        .copied()
        .unwrap_or(252) as u32;
    let ev_term = (ev_hp / 4).min(63);
    Some(((((base_hp + hp_dv) * 2 + ev_term) * level) / 100 + level + 10) as i32)
}

/// Infer 16-bit Hidden Power type bitmask from observed exact `max_hp` + gender.
pub fn infer_hp_type_mask_from_max_hp(
    species_id: &str,
    level: u8,
    gender: &str,
    observed_max_hp: i32,
) -> u16 {
    if observed_max_hp <= 0 {
        return u16::MAX;
    }
    let sp_id = toid(species_id);
    let Some(sp) = raw_dex_json().get("species").and_then(|m| m.get(&sp_id)) else {
        return u16::MAX;
    };
    let Some(base_hp) = sp
        .get("baseStats")
        .and_then(|b| b.get("hp"))
        .and_then(|v| v.as_u64())
    else {
        return u16::MAX;
    };
    let base_hp = base_hp as u32;
    let lv = level.max(1) as u32;

    let ratio: u32 = if let Some(gr) = sp.get("genderRatio") {
        let f = gr.get("F").and_then(|v| v.as_f64()).unwrap_or(0.0);
        (f * 254.0).round() as u32
    } else {
        match sp.get("gender").and_then(|v| v.as_str()) {
            Some("N") => 255,
            Some("F") => 254,
            Some("M") => 0,
            _ => 127,
        }
    };

    let (mut atk_min, mut atk_max) = (0u32, 15u32);
    if ratio > 0 && ratio < 254 {
        let threshold = ratio / 16;
        if gender == "F" {
            atk_max = threshold.saturating_sub(1);
        } else if gender == "M" {
            atk_min = threshold;
        }
    }

    let mut gender_mask: u16 = 0;
    for a in atk_min..=atk_max {
        for d in 0..=15u32 {
            let idx = 4 * (a & 3) + (d & 3);
            gender_mask |= 1u16 << idx;
        }
    }

    let mut max_hp_mask: u16 = 0;
    for hp_dv in 0..=15u32 {
        let m_hp = (((base_hp + hp_dv) * 2 + 63) * lv) / 100 + lv + 10;
        if m_hp as i32 == observed_max_hp {
            let atk_par = (hp_dv >> 3) & 1;
            let def_par = (hp_dv >> 2) & 1;
            for a in atk_min..=atk_max {
                if (a & 1) != atk_par {
                    continue;
                }
                for d in 0..=15u32 {
                    if (d & 1) != def_par {
                        continue;
                    }
                    let idx = 4 * (a & 3) + (d & 3);
                    max_hp_mask |= 1u16 << idx;
                }
            }
        }
    }

    let inter = max_hp_mask & gender_mask;
    if inter != 0 {
        inter
    } else {
        u16::MAX
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct LlogVol {
    pub key: String,
    pub start_turn: u16,
    pub move_key: Option<String>,
    pub source: Option<[usize; 2]>,
    pub counter: Option<i64>,
    pub last_tick_turn: u16,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LlogMon {
    pub appeared: bool,
    pub appear_count: i32,
    pub switch_in_turn: u16,
    pub active: bool,
    pub fainted: bool,
    pub status: String,
    pub rest: bool,
    pub slept: i32,
    pub tox_counter: Option<i32>,
    pub comp_brn: bool,
    pub comp_par: bool,
    pub boosts: [i8; 7],
    pub uses: BTreeMap<String, i32>,
    pub revealed_moves: BTreeSet<String>,
    pub item_original: Option<String>,
    pub item_current: Option<Option<String>>,
    pub item_gained: bool,
    pub volatiles: BTreeMap<String, LlogVol>,
    pub locked: Option<(String, i32)>,
    pub charging: Option<String>,
    pub must_recharge: bool,
    pub transformed_into: Option<[usize; 2]>,
    pub mimic_overlay: Option<String>,
    pub last_move: Option<String>,
    pub stall_streak: i32,
    pub last_protect_turn: u16,
    pub protected_this_turn: bool,
    pub saw_leftovers_heal: bool,
    pub saw_leftovers_heal_turn: u16,
    pub saw_berserk_gene: bool,
}

impl LlogMon {
    fn clear_on_exit(&mut self) {
        self.boosts = [0; 7];
        self.volatiles.clear();
        self.locked = None;
        self.charging = None;
        self.must_recharge = false;
        self.transformed_into = None;
        self.mimic_overlay = None;
        self.last_move = None;
        self.stall_streak = 0;
        self.protected_this_turn = false;
        self.tox_counter = None;
        self.comp_brn = false;
        self.comp_par = false;
        if self.status == "tox" {
            self.status = "psn".to_string();
        }
    }

    fn cure_status(&mut self) {
        self.status.clear();
        self.rest = false;
        self.slept = 0;
        self.volatiles.remove("nightmare");
    }

    fn apply_boost(&mut self, stat_idx: usize, delta: i8) {
        if delta == 0 || stat_idx >= 7 {
            return;
        }
        self.boosts[stat_idx] = (self.boosts[stat_idx] as i16 + delta as i16).clamp(-6, 6) as i8;
        if stat_idx == 4 && self.status == "par" {
            self.comp_par = false;
        }
        if stat_idx == 0 && self.status == "brn" {
            self.comp_brn = false;
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LlogSide {
    pub mons: Vec<LlogMon>,
    pub active_slot: Option<usize>,
    pub conditions: BTreeMap<String, u16>,
    pub pending_bp: bool,
    pub acted_this_turn: bool,
    pub fainted_this_turn: Option<usize>,
    pub fainted_last_turn: Option<usize>,
    pub last_move: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LlogWeather {
    pub key: String,
    pub upkeeps: u16,
    pub start_turn: u16,
    pub last_upkeep_turn: u16,
}

#[derive(Clone, Debug, Serialize)]
pub struct LlogState {
    pub sides: [LlogSide; 2],
    pub weather: Option<LlogWeather>,
    pub turn: u16,
    pub hr_count: usize,
    pub upkeep_this_turn: bool,
    pub turn_had_faint: bool,
    pub prev_turn_had_faint: bool,
    pub unrecognized_count: usize,
}

fn is_timed_side_cond(k: &str) -> bool {
    matches!(k, "reflect" | "lightscreen" | "safeguard")
}

fn is_thrash_move(m: &str) -> bool {
    matches!(m, "thrash" | "petaldance" | "outrage")
}

fn is_bind_move(m: &str) -> bool {
    matches!(m, "wrap" | "bind" | "firespin" | "clamp" | "whirlpool")
}

fn is_two_turn_charge_move(m: &str) -> bool {
    matches!(
        m,
        "fly" | "dig" | "solarbeam" | "skullbash" | "skyattack" | "razorwind"
    )
}

fn is_protect_move(m: &str) -> bool {
    matches!(m, "protect" | "detect" | "endure")
}

fn is_no_copy_volatile(k: &str) -> bool {
    matches!(
        k,
        "attract"
            | "defensecurl"
            | "destinybond"
            | "disable"
            | "encore"
            | "minimize"
            | "nightmare"
            | "partiallytrapped"
            | "rage"
            | "bide"
            | "furycutter"
    )
}

pub fn advance_llog_to_turn(info: &mut LlogState, target_turn: u16) {
    let start_turn = info.turn.max(1);
    if target_turn <= start_turn {
        return;
    }
    for t in (start_turn + 1)..=target_turn {
        let prev = t - 1;
        info.upkeep_this_turn = false;
        info.prev_turn_had_faint = info.turn_had_faint;
        info.turn_had_faint = false;
        if let Some(w) = info.weather.as_mut() {
            if w.start_turn <= prev && w.last_upkeep_turn != prev {
                w.upkeeps += 1;
                w.last_upkeep_turn = prev;
            }
            if w.upkeeps >= 5 || t.saturating_sub(w.start_turn) >= 5 {
                info.weather = None;
            }
        }
        for s in 0..2 {
            let side = &mut info.sides[s];
            side.acted_this_turn = false;
            side.pending_bp = false;
            side.fainted_last_turn = side.fainted_this_turn;
            side.fainted_this_turn = None;
            side.conditions
                .retain(|k, &mut st| !(is_timed_side_cond(k) && t.saturating_sub(st) >= 5));
            if let Some(a_slot) = side.active_slot {
                if let Some(m) = side.mons.get_mut(a_slot) {
                    if m.protected_this_turn {
                        m.stall_streak += 1;
                        m.last_protect_turn = prev;
                        m.protected_this_turn = false;
                    } else if m.last_protect_turn + 1 < t.max(1) {
                        m.stall_streak = 0;
                    }
                    let mut remove_ps = false;
                    if let Some(ps) = m.volatiles.get_mut("perishsong") {
                        if ps.start_turn <= prev && ps.last_tick_turn != prev {
                            let next = ps.counter.unwrap_or(3).saturating_sub(1);
                            ps.counter = Some(next);
                            ps.last_tick_turn = prev;
                            if next <= 0 {
                                remove_ps = true;
                            }
                        }
                    }
                    if remove_ps {
                        m.volatiles.remove("perishsong");
                    }
                }
            }
        }
        info.turn = t;
    }
}

pub fn parse_llog_html(html: &str, preview_sides: &[Vec<PreviewMonInfo>; 2]) -> LlogState {
    let mut info = LlogState {
        sides: [
            LlogSide {
                mons: vec![LlogMon::default(); preview_sides[0].len()],
                ..Default::default()
            },
            LlogSide {
                mons: vec![LlogMon::default(); preview_sides[1].len()],
                ..Default::default()
            },
        ],
        weather: None,
        turn: 1,
        hr_count: 0,
        upkeep_this_turn: false,
        turn_had_faint: false,
        prev_turn_had_faint: false,
        unrecognized_count: 0,
    };
    if html.is_empty() {
        return info;
    }

    let dict = jp_dict();
    let i18n = i18n_ja();
    let raw_dex = raw_dex_json();

    // Precompute sorted (norm_jp_species, slot_idx) per side (longest name first)
    let mut side_species_sorted: [Vec<(String, usize)>; 2] = [Vec::new(), Vec::new()];
    for s in 0..2 {
        for (idx, pm) in preview_sides[s].iter().enumerate() {
            if let Some(jp) = i18n.species.get(&pm.species_id) {
                let n = norm_jp(jp);
                if !n.is_empty() {
                    side_species_sorted[s].push((n, idx));
                }
            }
        }
        side_species_sorted[s].sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    }

    let find_explicit_slot = |side_idx: usize, text: &str| -> Option<usize> {
        let nt = norm_jp(text);
        for (sp_jp, idx) in &side_species_sorted[side_idx] {
            if nt.contains(sp_jp.as_str()) {
                return Some(*idx);
            }
        }
        None
    };

    static RE_TAG: OnceLock<Regex> = OnceLock::new();
    static RE_END: OnceLock<Regex> = OnceLock::new();
    static RE_BOLD: OnceLock<Regex> = OnceLock::new();
    static RE_BR: OnceLock<Regex> = OnceLock::new();
    let re_tag = RE_TAG.get_or_init(|| {
        Regex::new(r#"(?i)(<HR[^>]*>)|<P\s+ALIGN="?(left|right|center)"?\s*>"#).unwrap()
    });
    let re_end = RE_END.get_or_init(|| Regex::new(r"(?i)</P>|</BODY>").unwrap());
    let re_bold = RE_BOLD.get_or_init(|| Regex::new(r"(?is)<B>\s*([^<]+?)\s*</B>").unwrap());
    let re_br = RE_BR.get_or_init(|| Regex::new(r"(?i)<br\s*/?>").unwrap());

    enum Tok<'a> {
        Hr,
        Para(&'a str, &'a str),
    }
    let matches: Vec<_> = re_tag.captures_iter(html).collect();
    let mut tokens: Vec<Tok<'_>> = Vec::with_capacity(matches.len());
    for (idx, cap) in matches.iter().enumerate() {
        if cap.get(1).is_some() {
            tokens.push(Tok::Hr);
        } else if let Some(align_m) = cap.get(2) {
            let start = cap.get(0).unwrap().end();
            let next_start = matches
                .get(idx + 1)
                .map(|c| c.get(0).unwrap().start())
                .unwrap_or(html.len());
            let slice = &html[start..next_start];
            let block = match re_end.find(slice) {
                Some(m) => &slice[..m.start()],
                None => slice,
            };
            tokens.push(Tok::Para(align_m.as_str(), block));
        }
    }

    let consumed_berries: [(&str, &str); 13] = [
        ("おうごんのきのみ", "goldberry"),
        ("おうごんのみ", "goldberry"),
        ("きせきのきのみ", "miracleberry"),
        ("きせきのみ", "miracleberry"),
        ("はっかのきのみ", "mintberry"),
        ("はっかのみ", "mintberry"),
        ("まひなおしのきのみ", "przcureberry"),
        ("まひなおしのみ", "przcureberry"),
        ("こおりなおしのきのみ", "iceberry"),
        ("こおりなおしのみ", "iceberry"),
        ("やけどなおしのきのみ", "burntberry"),
        ("どくけしのみ", "psncureberry"),
        ("きのみジュース", "berryjuice"),
    ];

    let mut hr_count: usize = 0;
    let mut saw_p_before_first_hr = false;
    let mut first_p_was_sendout_only = false;
    let mut p_count: usize = 0;
    let mut in_initial_sendout_phase = false;

    for tok in tokens {
        let (align_raw, block) = match tok {
            Tok::Hr => {
                hr_count += 1;
                info.hr_count = hr_count;
                if p_count > 0 {
                    let next_turn: u16 = if !saw_p_before_first_hr {
                        if hr_count <= 1 {
                            1
                        } else {
                            (hr_count - 1).max(1) as u16
                        }
                    } else if first_p_was_sendout_only {
                        hr_count.max(1) as u16
                    } else {
                        (hr_count + 1) as u16
                    };
                    if in_initial_sendout_phase
                        && ((!saw_p_before_first_hr && hr_count >= 2)
                            || (saw_p_before_first_hr && hr_count >= 1))
                    {
                        in_initial_sendout_phase = false;
                        info.sides[0].acted_this_turn = false;
                        info.sides[1].acted_this_turn = false;
                    }
                    if next_turn > info.turn {
                        advance_llog_to_turn(&mut info, next_turn);
                    }
                }
                continue;
            }
            Tok::Para(a, b) => (a, b),
        };

        let align = align_raw.to_ascii_lowercase();
        let raw_clean = strip_html_tags(block)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let clean: String = raw_clean.chars().filter(|c| !c.is_whitespace()).collect();
        let norm_clean = norm_jp(&clean);

        if align == "center" {
            let turn_num = info.turn;
            if norm_clean.contains("雨が降り")
                || norm_clean.contains("あめがふり")
                || norm_clean.contains("日差しが強い")
                || norm_clean.contains("ひざしがつよい")
                || norm_clean.contains("砂嵐が")
                || norm_clean.contains("すなあらしが")
                || norm_clean.contains("砂嵐でダメージ")
            {
                info.upkeep_this_turn = true;
                if let Some(w) = info.weather.as_mut() {
                    if w.last_upkeep_turn != turn_num {
                        w.upkeeps += 1;
                        w.last_upkeep_turn = turn_num;
                        if w.upkeeps >= 5 {
                            info.weather = None;
                        }
                    }
                }
            } else if norm_clean.contains("雨はやんだ")
                || norm_clean.contains("あめはやんだ")
                || norm_clean.contains("雨が降り止んだ")
                || norm_clean.contains("日差しが戻った")
                || norm_clean.contains("日差しが弱まった")
                || norm_clean.contains("日差しが元に戻った")
                || norm_clean.contains("砂嵐はおさまった")
                || norm_clean.contains("砂嵐がおさまった")
            {
                info.weather = None;
            }
            continue;
        }

        let side_idx = if align == "left" { 0usize } else { 1usize };
        let foe_idx = 1 - side_idx;
        let turn_num = info.turn;

        let is_sendout = clean.contains("を繰り出した")
            || clean.contains("をくりだした")
            || clean.contains("ゆけっ！")
            || clean.contains("いけっ！")
            || clean.contains("出てこい");
        let is_drag = clean.contains("吹き飛ばされた")
            || clean.contains("ふきとばされた")
            || clean.contains("引きずり出された")
            || clean.contains("ひきずりだされた");

        let mut block_moves: Vec<String> = Vec::new();
        let mut first_move_start: Option<usize> = None;
        for bc in re_bold.captures_iter(block) {
            let b_norm = norm_jp(&bc[1]);
            if let Some(mid) = dict.moves_by_jp.get(&b_norm) {
                // Ignore effect expiry text (`にかかっていた<B>リフレクター</B>の効果がきれた`)
                let start = bc.get(0).unwrap().start();
                let end = bc.get(0).unwrap().end();
                let pref = norm_jp(&block[..start]);
                let suff = norm_jp(&block[end..]);
                let is_expiry = pref.ends_with("にかかっていた")
                    && (suff.starts_with("の効果がきれた")
                        || suff.starts_with("の効果が切れた")
                        || suff.starts_with("の効果がきえた")
                        || suff.starts_with("の効果が消えた")
                        || suff.starts_with("の効果がなくなった"));
                let is_trainer_sendout = is_sendout && suff.starts_with("は");
                if !is_expiry && !is_trainer_sendout {
                    if first_move_start.is_none() {
                        first_move_start = Some(start);
                    }
                    block_moves.push(mid.clone());
                }
            }
        }

        p_count += 1;
        if p_count == 1 {
            saw_p_before_first_hr = hr_count == 0;
            if is_sendout && block_moves.is_empty() {
                first_p_was_sendout_only = true;
                in_initial_sendout_phase = true;
            }
        }

        let block_lines: Vec<String> = re_br
            .split(block)
            .map(|raw_line| {
                strip_html_tags(raw_line)
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect::<String>()
            })
            .filter(|s| !s.is_empty())
            .collect();

        // 1. Switch / initial send-out / drag (scoped to the specific sendout/drag-in line)
        if is_sendout || is_drag {
            let target_side = if is_drag { foe_idx } else { side_idx };
            let target_text = if is_drag {
                block_lines
                    .iter()
                    .find(|l| {
                        l.contains("引きずり出された")
                            || l.contains("ひきずりだされた")
                            || l.contains("飛び出した")
                            || l.contains("とびだした")
                            || l.contains("出てきた")
                            || l.contains("でてきた")
                            || l.contains("を繰り出した")
                            || l.contains("をくりだした")
                    })
                    .or_else(|| {
                        block_lines.iter().find(|l| {
                            l.contains("吹き飛ばされた") || l.contains("ふきとばされた")
                        })
                    })
                    .map(String::as_str)
                    .unwrap_or(clean.as_str())
            } else {
                let raw_line = block_lines
                    .iter()
                    .find(|l| {
                        l.contains("を繰り出した")
                            || l.contains("をくりだした")
                            || l.contains("ゆけっ！")
                            || l.contains("いけっ！")
                            || l.contains("出てこい")
                    })
                    .map(String::as_str)
                    .unwrap_or(clean.as_str());
                // For ordinary switches like `スターミーを戻してカビゴンを繰り出した`,
                // search only after the withdrawal delimiter so the outgoing mon is not matched.
                raw_line
                    .rsplit_once("戻して")
                    .or_else(|| raw_line.rsplit_once("もどして"))
                    .or_else(|| raw_line.rsplit_once("引っ込めて"))
                    .or_else(|| raw_line.rsplit_once("ひっこめて"))
                    .map(|(_, tail)| tail)
                    .unwrap_or(raw_line)
            };
            if let Some(slot) = find_explicit_slot(target_side, target_text) {
                set_active(
                    &mut info,
                    target_side,
                    slot,
                    is_drag,
                    in_initial_sendout_phase && !is_drag,
                    raw_dex,
                );
            }
        }

        let move_failed = clean.contains("しかしうまく決まらなかった")
            || clean.contains("うまくきまらなかった")
            || clean.contains("攻撃は外れた")
            || clean.contains("攻撃ははずれた")
            || clean.contains("こうげきははずれた")
            || clean.contains("にはきかない")
            || clean.contains("には効かない")
            || clean.contains("攻撃を守った")
            || clean.contains("攻撃をまもった")
            || clean.contains("攻撃を防いだ")
            || clean.contains("まもりきった")
            || clean.contains("守りきった");

        // 2. Move execution (match actor only in text before `<B>move</B>`)
        if let Some(mv_id) = block_moves.first().cloned() {
            let actor_prefix = first_move_start
                .map(|pos| strip_html_tags(&block[..pos]))
                .unwrap_or_default();
            let actor_slot = find_explicit_slot(side_idx, &actor_prefix)
                .or(info.sides[side_idx].active_slot);
            let foe_slot = info.sides[foe_idx].active_slot;

            if let Some(a_slot) = actor_slot {
                if info.sides[side_idx].active_slot != Some(a_slot) {
                    set_active(&mut info, side_idx, a_slot, false, false, raw_dex);
                }
                info.sides[side_idx].acted_this_turn = true;
                info.sides[side_idx].last_move = Some(mv_id.clone());
                if mv_id == "batonpass" && !move_failed {
                    info.sides[side_idx].pending_bp = true;
                }

                let releasing_charge = info.sides[side_idx].mons[a_slot]
                    .charging
                    .as_deref()
                    == Some(mv_id.as_str());
                if releasing_charge {
                    info.sides[side_idx].mons[a_slot].charging = None;
                }
                info.sides[side_idx].mons[a_slot].must_recharge = false;
                info.sides[side_idx].mons[a_slot].volatiles.remove("destinybond");
                info.sides[side_idx].mons[a_slot].last_move = Some(mv_id.clone());
                // NC2000 Destiny Bond expires after the foe's own move if the holder survives
                if let Some(f_slot) = foe_slot {
                    if !info.sides[foe_idx].mons[f_slot].fainted {
                        info.sides[foe_idx].mons[f_slot]
                            .volatiles
                            .remove("destinybond");
                    }
                }

                if !releasing_charge && mv_id != "struggle" {
                    *info.sides[side_idx].mons[a_slot]
                        .uses
                        .entry(mv_id.clone())
                        .or_insert(0) += 1;
                }
                if info.sides[side_idx].mons[a_slot].transformed_into.is_none()
                    && info.sides[side_idx].mons[a_slot].mimic_overlay.as_deref()
                        != Some(mv_id.as_str())
                    && mv_id != "struggle"
                {
                    info.sides[side_idx].mons[a_slot]
                        .revealed_moves
                        .insert(mv_id.clone());
                }

                // Two-turn charging
                if is_two_turn_charge_move(&mv_id) && !move_failed && !releasing_charge {
                    let instant_solar = mv_id == "solarbeam"
                        && info.weather.as_ref().map(|w| w.key.as_str()) == Some("sunnyday");
                    let charge_cue = clean.contains("空高く飛び上がった")
                        || clean.contains("穴を掘った")
                        || clean.contains("地下深く潜り込んだ")
                        || clean.contains("光を吸収")
                        || clean.contains("頭を引っ込めた");
                    let dmg_cue = clean.contains("ダメージ")
                        || clean.contains("急所に当たった")
                        || clean.contains("たおれた")
                        || clean.contains("倒れた");
                    if !instant_solar && (charge_cue || !dmg_cue) {
                        info.sides[side_idx].mons[a_slot].charging = Some(mv_id.clone());
                    }
                }
                if mv_id == "hyperbeam" && !move_failed {
                    info.sides[side_idx].mons[a_slot].must_recharge = true;
                }
                if is_protect_move(&mv_id) && !move_failed {
                    info.sides[side_idx].mons[a_slot].protected_this_turn = true;
                }
                if is_thrash_move(&mv_id) && !move_failed {
                    let n = info.sides[side_idx].mons[a_slot]
                        .locked
                        .as_ref()
                        .filter(|(m, _)| m == &mv_id)
                        .map(|(_, c)| c + 1)
                        .unwrap_or(1);
                    info.sides[side_idx].mons[a_slot].locked = Some((mv_id.clone(), n));
                }

                // Self effects
                if !move_failed {
                    let actor = &mut info.sides[side_idx].mons[a_slot];
                    match mv_id.as_str() {
                        "rest" => {
                            actor.rest = true;
                            actor.status = "slp".to_string();
                            actor.slept = 0;
                            actor.volatiles.remove("nightmare");
                        }
                        "substitute" | "mist" | "focusenergy" | "defensecurl" | "minimize"
                        | "bide" | "rage" | "destinybond" => {
                            actor.volatiles.insert(
                                mv_id.clone(),
                                LlogVol {
                                    key: mv_id.clone(),
                                    start_turn: turn_num,
                                    move_key: None,
                                    source: None,
                                    counter: None,
                                    last_tick_turn: turn_num,
                                },
                            );
                        }
                        _ => {}
                    }
                }
            }

            // Field / side / foe move effects
            if !move_failed {
                match mv_id.as_str() {
                    "raindance" | "sunnyday" | "sandstorm" => {
                        info.weather = Some(LlogWeather {
                            key: mv_id.clone(),
                            upkeeps: 0,
                            start_turn: turn_num,
                            last_upkeep_turn: 0,
                        });
                    }
                    "reflect" | "lightscreen" | "safeguard" => {
                        info.sides[side_idx]
                            .conditions
                            .entry(mv_id.clone())
                            .or_insert(turn_num);
                    }
                    "spikes" => {
                        info.sides[foe_idx]
                            .conditions
                            .entry("spikes".to_string())
                            .or_insert(turn_num);
                    }
                    "rapidspin" => {
                        info.sides[side_idx].conditions.remove("spikes");
                        if let Some(a) = actor_slot {
                            info.sides[side_idx].mons[a].volatiles.remove("leechseed");
                            info.sides[side_idx].mons[a]
                                .volatiles
                                .remove("partiallytrapped");
                        }
                    }
                    "haze" => {
                        for s in 0..2 {
                            if let Some(a) = info.sides[s].active_slot {
                                let m = &mut info.sides[s].mons[a];
                                m.boosts = [0; 7];
                                m.comp_brn = false;
                                m.comp_par = false;
                            }
                        }
                    }
                    "healbell" => {
                        for m in &mut info.sides[side_idx].mons {
                            if !m.fainted {
                                m.cure_status();
                            }
                        }
                    }
                    "perishsong" => {
                        for s in 0..2 {
                            if let Some(a) = info.sides[s].active_slot {
                                info.sides[s].mons[a]
                                    .volatiles
                                    .entry("perishsong".to_string())
                                    .or_insert(LlogVol {
                                        key: "perishsong".to_string(),
                                        start_turn: turn_num,
                                        move_key: None,
                                        source: None,
                                        counter: Some(3),
                                        last_tick_turn: turn_num,
                                    });
                            }
                        }
                    }
                    _ => {}
                }

                if let Some(f_slot) = foe_slot {
                    let src = actor_slot.map(|a| [side_idx, a]);
                    let foe_last_mv = info.sides[foe_idx].mons[f_slot].last_move.clone();
                    let foe_mon = &mut info.sides[foe_idx].mons[f_slot];
                    match mv_id.as_str() {
                        "leechseed" | "nightmare" | "attract" | "foresight" => {
                            foe_mon.volatiles.insert(
                                mv_id.clone(),
                                LlogVol {
                                    key: mv_id.clone(),
                                    start_turn: turn_num,
                                    move_key: None,
                                    source: src,
                                    counter: None,
                                    last_tick_turn: turn_num,
                                },
                            );
                        }
                        "meanlook" | "spiderweb" => {
                            foe_mon.volatiles.insert(
                                "trapped".to_string(),
                                LlogVol {
                                    key: "trapped".to_string(),
                                    start_turn: turn_num,
                                    move_key: None,
                                    source: src,
                                    counter: None,
                                    last_tick_turn: turn_num,
                                },
                            );
                        }
                        "encore" => {
                            if let Some(lm) = foe_last_mv {
                                foe_mon.volatiles.insert(
                                    "encore".to_string(),
                                    LlogVol {
                                        key: "encore".to_string(),
                                        start_turn: turn_num,
                                        move_key: Some(lm),
                                        source: None,
                                        counter: None,
                                        last_tick_turn: turn_num,
                                    },
                                );
                            }
                        }
                        "disable" => {
                            let dm = block_moves
                                .iter()
                                .find(|m| m.as_str() != "disable")
                                .cloned()
                                .or(foe_last_mv);
                            if let Some(dm) = dm {
                                foe_mon.volatiles.insert(
                                    "disable".to_string(),
                                    LlogVol {
                                        key: "disable".to_string(),
                                        start_turn: turn_num,
                                        move_key: Some(dm),
                                        source: None,
                                        counter: None,
                                        last_tick_turn: turn_num,
                                    },
                                );
                            }
                        }
                        "confuseray" | "supersonic" | "sweetkiss" | "swagger" => {
                            foe_mon.volatiles.insert(
                                "confusion".to_string(),
                                LlogVol {
                                    key: "confusion".to_string(),
                                    start_turn: turn_num,
                                    move_key: None,
                                    source: None,
                                    counter: None,
                                    last_tick_turn: turn_num,
                                },
                            );
                        }
                        "curse" => {
                            let is_ghost = actor_slot
                                .and_then(|a| preview_sides[side_idx].get(a))
                                .and_then(|pm| raw_dex.get("species")?.get(&pm.species_id)?.get("types")?.as_array())
                                .map(|arr| arr.iter().any(|t| t.as_str() == Some("Ghost")))
                                .unwrap_or(false);
                            if is_ghost
                                || clean.contains("のろいをかけた")
                                || clean.contains("呪いをかけた")
                            {
                                foe_mon.volatiles.insert(
                                    "curse".to_string(),
                                    LlogVol {
                                        key: "curse".to_string(),
                                        start_turn: turn_num,
                                        move_key: None,
                                        source: None,
                                        counter: None,
                                        last_tick_turn: turn_num,
                                    },
                                );
                            }
                        }
                        _ if is_bind_move(&mv_id) => {
                            foe_mon.volatiles.insert(
                                "partiallytrapped".to_string(),
                                LlogVol {
                                    key: "partiallytrapped".to_string(),
                                    start_turn: turn_num,
                                    move_key: Some(mv_id.clone()),
                                    source: src,
                                    counter: None,
                                    last_tick_turn: turn_num,
                                },
                            );
                        }
                        _ => {}
                    }
                }
            }
        }

        // 3. Line-by-line status, boosts, faints, sleep ticks, items, side-condition expiry
        let first_move = block_moves.first().map(String::as_str);
        let mut saw_self_damage_cue = false;
        for line_clean in &block_lines {
            let line_norm = norm_jp(line_clean);

            // Determine subject side/slot for this line.
            // Prefer currently active mons (never attribute to un-appeared mirror species),
            // and disambiguate mirror matches using block ownership & faint/move context.
            let line_mentions_slot = |s: usize, slot: usize| -> bool {
                side_species_sorted[s]
                    .iter()
                    .find(|(_, idx)| *idx == slot)
                    .map(|(sp_jp, _)| line_norm.contains(sp_jp.as_str()))
                    .unwrap_or(false)
            };
            let own_active_match = info.sides[side_idx]
                .active_slot
                .filter(|&slot| line_mentions_slot(side_idx, slot));
            let foe_active_match = info.sides[foe_idx]
                .active_slot
                .filter(|&slot| line_mentions_slot(foe_idx, slot));

            let is_faint_line = line_clean.contains("たおれた") || line_clean.contains("倒れた");
            let is_boost_up = line_clean.contains("あがった") || line_clean.contains("上がった");
            let is_pure_self_status_move = matches!(
                first_move,
                Some(
                    "bellydrum"
                        | "swordsdance"
                        | "curse"
                        | "agility"
                        | "growth"
                        | "amnesia"
                        | "barrier"
                        | "acidarmor"
                        | "meditate"
                        | "sharpen"
                        | "minimize"
                        | "defensecurl"
                        | "harden"
                        | "withdraw"
                        | "doubleteam"
                        | "focusenergy"
                        | "rest"
                        | "substitute"
                        | "recover"
                        | "softboiled"
                        | "milkdrink"
                        | "moonlight"
                        | "morningsun"
                        | "synthesis"
                )
            );
            let is_self_boost_move = is_pure_self_status_move
                || matches!(
                    first_move,
                    Some("ancientpower" | "steelwing" | "metalclaw" | "rage")
                );
            let is_cant_sleep = line_clean.contains("ぐうぐう眠っている")
                || line_clean.contains("ぐうぐうねむっている");
            let is_cant_par = line_clean.contains("しびれて動けない")
                || line_clean.contains("しびれてうごけない")
                || line_clean.contains("痺れて動けない")
                || line_clean.contains("痺れてうごけない");
            let is_cant_frz = line_clean.contains("凍って動けない")
                || line_clean.contains("こおってうごけない")
                || line_clean.contains("凍っていて動けない")
                || line_clean.contains("こおっていてうごけない")
                || line_clean.contains("凍りついて動けない")
                || line_clean.contains("こおりついてうごけない");
            let is_cant_flinch = line_clean.contains("ひるんで動けない")
                || line_clean.contains("怯んで動けない")
                || line_clean.contains("ひるんで技が出せない")
                || line_clean.contains("ひるんでわざがだせない")
                || line_clean.contains("ひるんだ")
                || line_clean.contains("怯んだ");
            let is_cant_recharge =
                line_clean.contains("反動で動けない") || line_clean.contains("はんどうでうごけない");
            let is_cant_attract = line_clean.contains("メロメロで技が出せない")
                || line_clean.contains("メロメロで技がだせない")
                || line_clean.contains("メロメロで技がだせなかった")
                || line_clean.contains("メロメロで技が出せなかった")
                || line_clean.contains("メロメロでわざがだせない")
                || line_clean.contains("メロメロで動けない");
            let is_confusion_self_hit = line_clean.contains("わからず自分を攻撃")
                || line_clean.contains("わからずじぶんをこうげき")
                || line_clean.contains("自分を攻撃した")
                || line_clean.contains("じぶんをこうげきした");
            let is_cant_or_self_hit = is_cant_sleep
                || is_cant_par
                || is_cant_frz
                || is_cant_flinch
                || is_cant_recharge
                || is_cant_attract
                || is_confusion_self_hit;

            if line_clean.contains("反動を")
                || line_clean.contains("はんどうを")
                || line_clean.contains("反動で")
                || line_clean.contains("はんどうで")
                || is_confusion_self_hit
            {
                saw_self_damage_cue = true;
            }

            let is_curse_self_spe_drop = first_move == Some("curse")
                && (line_clean.contains("すばやさ") || line_clean.contains("素早さ"))
                && (line_clean.contains("さがった") || line_clean.contains("下がった"));

            let is_self_owned_cue = block_moves.is_empty()
                || is_cant_or_self_hit
                || line_norm.contains("たべのこし")
                || line_norm.contains("せんせいのツメ")
                || line_norm.contains("おうじゃのしるし")
                || line_norm.contains("はかいのいでんし")
                || line_clean.contains("毒のダメージ")
                || line_clean.contains("どくのダメージ")
                || line_clean.contains("やけどのダメージ")
                || line_clean.contains("火傷のダメージ")
                || line_clean.contains("目を覚ました")
                || line_clean.contains("めをさました")
                || line_clean.contains("氷が溶けた")
                || line_clean.contains("氷がとけた")
                || line_clean.contains("こおりがとけた")
                || is_curse_self_spe_drop
                || (is_boost_up && is_self_boost_move && first_move != Some("swagger"));

            let (subj_side, subj_slot) =
                if let (true, Some(own_s), Some(foe_s)) =
                    (is_faint_line, own_active_match, foe_active_match)
                {
                    let own_already_fainted = info.sides[side_idx].mons[own_s].fainted;
                    let foe_already_fainted = info.sides[foe_idx].mons[foe_s].fainted;
                    if foe_already_fainted && !own_already_fainted {
                        (side_idx, Some(own_s))
                    } else if own_already_fainted && !foe_already_fainted {
                        (foe_idx, Some(foe_s))
                    } else if block_moves.is_empty()
                        || move_failed
                        || saw_self_damage_cue
                        || is_pure_self_status_move
                        || matches!(first_move, Some("explosion" | "selfdestruct"))
                    {
                        (side_idx, Some(own_s))
                    } else {
                        (foe_idx, Some(foe_s))
                    }
                } else if is_self_owned_cue {
                if let Some(s) = own_active_match {
                    (side_idx, Some(s))
                } else if let Some(s) = foe_active_match {
                    (foe_idx, Some(s))
                } else {
                    (side_idx, info.sides[side_idx].active_slot)
                }
            } else if let Some(s) = foe_active_match {
                (foe_idx, Some(s))
            } else if let Some(s) = own_active_match {
                (side_idx, Some(s))
            } else {
                (side_idx, info.sides[side_idx].active_slot)
            };

            // Side condition expiry
            if line_clean.contains("効果がきれた")
                || line_clean.contains("効果が切れた")
                || line_clean.contains("効果がなくなった")
            {
                if line_norm.contains("リフレクター") {
                    info.sides[subj_side].conditions.remove("reflect");
                }
                if line_norm.contains("ひかりのかべ") {
                    info.sides[subj_side].conditions.remove("lightscreen");
                }
                if line_norm.contains("しんぴのまもり") {
                    info.sides[subj_side].conditions.remove("safeguard");
                }
            }

            let Some(slot) = subj_slot else {
                continue;
            };
            if is_cant_or_self_hit {
                info.sides[subj_side].acted_this_turn = true;
                info.sides[subj_side].pending_bp = false;
                let m = &mut info.sides[subj_side].mons[slot];
                m.locked = None;
                m.charging = None;
                m.volatiles.remove("destinybond");
                if is_cant_recharge {
                    m.must_recharge = false;
                }
            }
            let mon = &mut info.sides[subj_side].mons[slot];

            // Faint (also marks `turn_had_faint` for Castle Turn-Cut protection)
            if is_faint_line {
                mon.fainted = true;
                mon.active = false;
                mon.status = "fnt".to_string();
                mon.clear_on_exit();
                info.sides[subj_side].pending_bp = false;
                info.sides[subj_side].fainted_this_turn = Some(slot);
                info.turn_had_faint = true;
                for s in 0..2 {
                    for m in &mut info.sides[s].mons {
                        m.volatiles.retain(|k, v| {
                            !(matches!(
                                k.as_str(),
                                "trapped" | "partiallytrapped" | "attract" | "foresight"
                            ) && v.source == Some([subj_side, slot]))
                        });
                    }
                }
                continue;
            }

            // Perish Song tick / count 0 & other EOT residual cues mark `upkeep_this_turn = true`
            let is_leech_seed_eot = (line_clean.contains("やどりぎ")
                || line_clean.contains("宿り木"))
                && (line_clean.contains("吸い取")
                    || line_clean.contains("すいと")
                    || line_clean.contains("体力")
                    || line_clean.contains("ダメージ"));
            let is_nightmare_eot = (line_clean.contains("あくむ")
                || line_clean.contains("悪夢"))
                && (line_clean.contains("うなされ")
                    || line_clean.contains("ダメージ")
                    || line_clean.contains("体力"));
            let is_bind_eot = block_moves.is_empty()
                && (line_clean.contains("締め付けられて")
                    || line_clean.contains("しめつけられて")
                    || line_clean.contains("巻き付かれて")
                    || line_clean.contains("まきつかれて")
                    || line_clean.contains("からではさまれ")
                    || ((line_clean.contains("炎の渦")
                        || line_clean.contains("ほのおのうず")
                        || line_clean.contains("うずしお")
                        || line_clean.contains("渦潮"))
                        && line_clean.contains("ダメージ")));
            if line_clean.contains("ほろびのカウント")
                || line_clean.contains("滅びのカウント")
                || is_leech_seed_eot
                || is_nightmare_eot
                || is_bind_eot
                || line_clean.contains("のろいで体力")
                || line_clean.contains("呪いで体力")
                || line_clean.contains("砂嵐が襲う")
                || line_clean.contains("すなあらしがおそう")
            {
                info.upkeep_this_turn = true;
                if line_clean.contains("カウントが0") || line_clean.contains("カウントが０") {
                    mon.volatiles.remove("perishsong");
                }
            }

            // Substitute broke
            if line_clean.contains("みがわりは消えた")
                || line_clean.contains("身代わりは消えた")
                || line_clean.contains("みがわりがきえた")
            {
                mon.volatiles.remove("substitute");
            }

            // Confusion
            if line_clean.contains("混乱した") || line_clean.contains("こんらんした") {
                mon.volatiles.insert(
                    "confusion".to_string(),
                    LlogVol {
                        key: "confusion".to_string(),
                        start_turn: turn_num,
                        move_key: None,
                        source: None,
                        counter: None,
                        last_tick_turn: turn_num,
                    },
                );
            } else if line_clean.contains("混乱がとけた")
                || line_clean.contains("こんらんがとけた")
                || line_clean.contains("正気を取り戻した")
            {
                mon.volatiles.remove("confusion");
            }

            // Sleep turn counter
            if is_cant_sleep {
                mon.status = "slp".to_string();
                mon.slept += 1;
            }

            // Boosts
            if line_clean.contains("あがった")
                || line_clean.contains("さがった")
                || line_clean.contains("上がった")
                || line_clean.contains("下がった")
            {
                let delta: i8 = if line_norm.contains("さいだいまで")
                    || line_norm.contains("最大まで")
                {
                    12
                } else if line_norm.contains("ぐぐーん")
                    || line_norm.contains("ぐーん")
                    || line_norm.contains("ぐ〜ん")
                    || line_norm.contains("ぐ～ん")
                {
                    2
                } else if line_clean.contains("あがった") || line_clean.contains("上がった") {
                    1
                } else if line_norm.contains("がくっと")
                    || line_norm.contains("がくーん")
                    || line_norm.contains("がく〜ん")
                    || line_norm.contains("がく～ん")
                {
                    -2
                } else {
                    -1
                };
                let stat_pairs: [(&str, usize); 14] = [
                    ("こうげき", 0),
                    ("攻撃", 0),
                    ("ぼうぎょ", 1),
                    ("防御", 1),
                    ("とくこう", 2),
                    ("特攻", 2),
                    ("とくぼう", 3),
                    ("特防", 3),
                    ("すばやさ", 4),
                    ("素早さ", 4),
                    ("めいちゅう", 5),
                    ("命中", 5),
                    ("かいひ", 6),
                    ("回避", 6),
                ];
                let mut seen_stat = [false; 7];
                for (jp, idx) in stat_pairs {
                    if line_clean.contains(jp) && !seen_stat[idx] {
                        seen_stat[idx] = true;
                        mon.apply_boost(idx, delta);
                    }
                }
            }

            // Statuses
            if !mon.fainted {
                if line_clean.contains("もうどくをあびた")
                    || line_clean.contains("猛毒をあびた")
                    || line_clean.contains("猛毒におかされた")
                    || line_clean.contains("もうどくにおかされた")
                {
                    mon.status = "tox".to_string();
                    mon.tox_counter = Some(0);
                } else if line_clean.contains("どくをあびた")
                    || line_clean.contains("毒をあびた")
                    || line_clean.contains("毒におかされた")
                    || line_clean.contains("どくにおかされた")
                {
                    mon.status = "psn".to_string();
                } else if line_clean.contains("やけどを負った")
                    || line_clean.contains("火傷を負った")
                    || line_clean.contains("やけどをおった")
                    || line_clean.contains("火傷をおった")
                    || line_clean.contains("火傷した")
                    || line_clean.contains("やけどした")
                {
                    mon.status = "brn".to_string();
                    mon.comp_brn = true;
                } else if line_clean.contains("まひして技が出にくくなった")
                    || line_clean.contains("麻痺して技が出にくくなった")
                    || line_clean.contains("まひした")
                    || line_clean.contains("麻痺した")
                {
                    mon.status = "par".to_string();
                    mon.comp_par = true;
                } else if (line_clean.contains("眠ってしまった")
                    || line_clean.contains("ねむってしまった")
                    || line_clean.contains("眠りはじめた")
                    || line_clean.contains("ねむりはじめた"))
                    && !block_moves.iter().any(|m| m == "rest")
                {
                    mon.status = "slp".to_string();
                    mon.rest = false;
                    mon.slept = 0;
                } else if line_clean.contains("凍りついた")
                    || line_clean.contains("こおりついた")
                    || line_clean.contains("凍りづけになった")
                    || line_clean.contains("こおりづけになった")
                {
                    mon.status = "frz".to_string();
                }

                if line_clean.contains("目を覚ました")
                    || line_clean.contains("めをさました")
                    || line_clean.contains("氷が溶けた")
                    || line_clean.contains("氷がとけた")
                    || line_clean.contains("こおりがとけた")
                {
                    mon.cure_status();
                }

                // Residual poison/burn damage tick
                if line_clean.contains("毒のダメージ")
                    || line_clean.contains("どくのダメージ")
                    || line_clean.contains("やけどのダメージ")
                    || line_clean.contains("火傷のダメージ")
                {
                    info.upkeep_this_turn = true;
                    if let Some(tc) = mon.tox_counter.as_mut() {
                        *tc += 1;
                    }
                }
            }

            // Item reveals
            if line_norm.contains("たべのこし") {
                info.upkeep_this_turn = true;
                mon.saw_leftovers_heal = true;
                mon.saw_leftovers_heal_turn = turn_num;
                if !mon.item_gained && mon.item_original.is_none() {
                    mon.item_original = Some("leftovers".to_string());
                }
                mon.item_current = Some(Some("leftovers".to_string()));
            } else if line_norm.contains("せんせいのツメ") {
                if !mon.item_gained && mon.item_original.is_none() {
                    mon.item_original = Some("quickclaw".to_string());
                }
                mon.item_current = Some(Some("quickclaw".to_string()));
            } else if line_norm.contains("きあいのハチマキ") {
                if !mon.item_gained && mon.item_original.is_none() {
                    mon.item_original = Some("focusband".to_string());
                }
                mon.item_current = Some(Some("focusband".to_string()));
            } else if line_norm.contains("おうじゃのしるし") {
                if !mon.item_gained && mon.item_original.is_none() {
                    mon.item_original = Some("kingsrock".to_string());
                }
                mon.item_current = Some(Some("kingsrock".to_string()));
            } else if line_norm.contains("はかいのいでんし") {
                mon.saw_berserk_gene = true;
                if !mon.item_gained && mon.item_original.is_none() {
                    mon.item_original = Some("berserkgene".to_string());
                }
                mon.item_current = Some(None);
                mon.apply_boost(0, 2);
                mon.volatiles.insert(
                    "confusion".to_string(),
                    LlogVol {
                        key: "confusion".to_string(),
                        start_turn: turn_num,
                        move_key: None,
                        source: None,
                        counter: None,
                        last_tick_turn: turn_num,
                    },
                );
            } else {
                for (jp_berry, item_id) in consumed_berries {
                    if line_norm.contains(jp_berry) {
                        if !mon.item_gained && mon.item_original.is_none() {
                            mon.item_original = Some(item_id.to_string());
                        }
                        mon.item_current = Some(None);
                        if matches!(
                            item_id,
                            "miracleberry"
                                | "mintberry"
                                | "przcureberry"
                                | "iceberry"
                                | "burntberry"
                                | "psncureberry"
                        ) {
                            mon.cure_status();
                        }
                        break;
                    }
                }
            }
        }
    }

    info
}

fn set_active(
    info: &mut LlogState,
    side_idx: usize,
    slot: usize,
    is_drag: bool,
    is_initial: bool,
    _raw_dex: &serde_json::Value,
) {
    if slot >= info.sides[side_idx].mons.len() {
        return;
    }
    if info.sides[side_idx].active_slot == Some(slot)
        && info.sides[side_idx].mons[slot].active
        && !info.sides[side_idx].mons[slot].fainted
    {
        info.sides[side_idx].mons[slot].appeared = true;
        info.sides[side_idx].mons[slot].appear_count =
            info.sides[side_idx].mons[slot].appear_count.max(1);
        return;
    }

    let bp = info.sides[side_idx].pending_bp && !is_drag;
    let mut inherit: Option<([i8; 7], BTreeMap<String, LlogVol>, Option<i32>, bool, bool)> = None;

    if let Some(old_slot) = info.sides[side_idx].active_slot {
        if old_slot != slot {
            let old_mon = &mut info.sides[side_idx].mons[old_slot];
            old_mon.active = false;
            if bp {
                let mut copied = BTreeMap::new();
                for (k, v) in &old_mon.volatiles {
                    if !is_no_copy_volatile(k) {
                        copied.insert(k.clone(), v.clone());
                    }
                }
                inherit = Some((
                    old_mon.boosts,
                    copied,
                    old_mon.tox_counter,
                    old_mon.comp_brn,
                    old_mon.comp_par,
                ));
            }
            old_mon.clear_on_exit();
            // Clear or transfer sourced traps/binds/attract from both sides,
            // and clear foe's Destiny Bond on switch-out (NC2000 rule).
            if let Some(foe_active) = info.sides[1 - side_idx].active_slot {
                if let Some(foe_mon) = info.sides[1 - side_idx].mons.get_mut(foe_active) {
                    foe_mon.volatiles.remove("destinybond");
                }
            }
            for s in 0..2 {
                for m in &mut info.sides[s].mons {
                    if bp {
                        if let Some(v) = m.volatiles.get_mut("trapped") {
                            if v.source == Some([side_idx, old_slot]) {
                                v.source = Some([side_idx, slot]);
                            }
                        }
                    }
                    m.volatiles.retain(|k, v| {
                        !(v.source == Some([side_idx, old_slot])
                            && (matches!(k.as_str(), "partiallytrapped" | "attract")
                                || (!bp && k == "trapped")))
                    });
                }
            }
        }
    }

    let turn_num = info.turn;
    info.sides[side_idx].pending_bp = false;
    if !is_initial {
        info.sides[side_idx].acted_this_turn = true;
    }
    info.sides[side_idx].active_slot = Some(slot);

    let target = &mut info.sides[side_idx].mons[slot];
    target.appeared = true;
    target.appear_count += 1;
    target.switch_in_turn = if is_initial { 0 } else { turn_num };
    target.active = true;
    if let Some((boosts, vols, tox, cbrn, cpar)) = inherit {
        target.boosts = boosts;
        target.volatiles = vols;
        target.tox_counter = tox;
        target.comp_brn = cbrn;
        target.comp_par = cpar;
    }
    if target.status == "brn" {
        target.comp_brn = true;
    }
    if target.status == "par" {
        target.comp_par = true;
    }
}

/// Unused-import guard for `HashMap` if needed later.
#[allow(dead_code)]
fn _unused(_: HashMap<String, String>) {}
