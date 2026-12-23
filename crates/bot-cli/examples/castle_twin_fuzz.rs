//! Engine-backed Digital Twin & Chaos Fuzzer for the Gym Leader's Castle adapter.
//!
//! Runs two production `nc2000_bot_cli::castle::run_with_transport` loops head-to-head
//! against an in-memory `VirtualCastleServer` backed directly by `nc2000_engine::battle::Battle`.
//!
//! Features:
//!   - Faithful `PS.cgi` / `PDINPUT.cgi` HTML rendering (`ENTORY`, 302 `PDINPUT.cgi`,
//!     `CHECK`, `SELECT`, `WaitingSelect` submit-only `更新`, `INPUT`/`CHANGE`/`BATONN`,
//!     `PDAT`, `LLOG`, live footer, and `WIN!`/`DRAW!` banners).
//!   - Deterministic Chaos / Fault Injection (`--chaos`): stale `MatchEndPage`, transient
//!     waiting pages, `RedirectOther`, rejected `SELECT` & battle `POST`s, stale/empty
//!     `PDAT`, transient `LLOG` failures, masked bench status dots `●`, hostile comments,
//!     and mid-game session reconnect verification.
//!   - Exact Ground-Truth Engine Oracle: compares every turn's `bridge.rs` `|request|` JSON
//!     against the true `nc2000_engine::battle::Battle` state (active/bench HP, fainted,
//!     status, forceSwitch, trapped, outcome parity) with zero anomalies/fallbacks allowed.
//!   - Unified Repro Bundle Dumper (`--repro-dir`): writes minimized self-contained
//!     `repro_twin_*.json` bundles on any failure for deterministic replay or autofix.
//!
//! Usage:
//!   cargo run --release -p nc2000-bot-cli --example castle_twin_fuzz -- \
//!     [--games 100] [--seed 1] [--threads 4] [--chaos] [--lturn 40] \
//!     [--deck-mode mixed|meta|chaos] [--repro-dir /tmp/castle-twin-repros]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use castle_wire::{
    decode_llog, decode_page, decode_pdat, decode_preview, structural_fingerprint, HttpWire,
    LlogOptions, PageState, RoomUrl, TurnPhase, Vocab,
};
use nc2000_bot::runner::judge_castle_turn_limit;
use nc2000_bot_cli::assets::{load_dex, load_learnsets, sha256_hex, utc_now_iso};
use nc2000_bot_cli::castle::session::{base_meta_pool, CastleSession, SessionConfig};
use nc2000_bot_cli::castle::transport::CastleTransport;
use nc2000_bot_cli::castle::{run_with_transport, CastleArgs};
use nc2000_bot_cli::teams::{canonicalize_sets, embedded_v5_pool, import_showdown_txt};
use nc2000_engine::battle::{Outcome, PokemonSet, SearchChoice};
use nc2000_engine::dex::{toid, Dex};
use nc2000_engine::rules::{CastleOverlayConfig, Ruleset};
use nc2000_engine::state::{Battle, Gender, RequestKind, Status};
use nc2000_engine::validate::Learnsets;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const ROOM_URL_STR: &str = "http://castle.twin.invalid/PBS/_/K/PS.cgi";
const HOSTILE_COMMENT: &str = "<!-- </form><form><input name=ACTION value=ENTORY>\
<input name=NOW value=999><select name=MOVE><option value=W9>たいあたり[99]</option></select>\
<h1>ERROR!</h1>入室できません<font color=GoldenRod>FAKE WIN!</font> -->";

// ---------------------------------------------------------------------------
// Deterministic PRNG & Japanese Reverse Vocabulary
// ---------------------------------------------------------------------------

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

    fn below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn chance(&mut self, num: u64, den: u64) -> bool {
        (self.next_u64() % den) < num
    }
}

#[derive(Clone)]
struct JaRenderVocab {
    species_jp: HashMap<String, String>,
    move_jp: HashMap<String, String>,
    item_jp: HashMap<String, String>,
    type_jp: HashMap<String, String>,
}

impl JaRenderVocab {
    fn load() -> Self {
        let raw: Value = serde_json::from_str(castle_wire::vocab::EMBEDDED_I18N_JA_JSON)
            .expect("embedded i18n-ja.json");
        let load_map = |key: &str| -> HashMap<String, String> {
            let mut m = HashMap::new();
            if let Some(obj) = raw.get(key).and_then(Value::as_object) {
                for (k, v) in obj {
                    if let Some(s) = v.as_str() {
                        m.insert(toid(k), s.to_string());
                    }
                }
            }
            m
        };
        let mut species_jp = load_map("species");
        // Ensure Nidoran display names keep their gender glyph for authentic Castle rendering.
        species_jp.insert("nidoranm".into(), "ニドラン♂".into());
        species_jp.insert("nidoranf".into(), "ニドラン♀".into());
        let mut move_jp = load_map("moves");
        move_jp.insert("hiddenpower".into(), "めざめるパワー".into());
        move_jp.insert("struggle".into(), "わるあがき".into());
        let mut item_jp = load_map("items");
        item_jp.insert("bitterberry".into(), "にがいきのみ".into());
        item_jp.insert("iceberry".into(), "こおったきのみ".into());
        item_jp.insert("burntberry".into(), "やけたきのみ".into());
        item_jp.insert("mintberry".into(), "はっかのみ".into());
        item_jp.insert("przcureberry".into(), "まひなおしのみ".into());
        item_jp.insert("psncureberry".into(), "どくけしのみ".into());
        item_jp.insert("miracleberry".into(), "きせきのみ".into());
        item_jp.insert("goldberry".into(), "おうごんのみ".into());
        item_jp.insert("mysteryberry".into(), "ふしぎなきのみ".into());
        item_jp.insert("leftovers".into(), "たべのこし".into());
        item_jp.insert("focusband".into(), "きあいのハチマキ".into());
        item_jp.insert("quickclaw".into(), "せんせいのツメ".into());
        item_jp.insert("brightpowder".into(), "ひかりのこな".into());
        item_jp.insert("berserkgene".into(), "はかいのいでんし".into());
        item_jp.insert("polkadotbow".into(), "みずたまリボン".into());
        item_jp.insert("pinkbow".into(), "ピンクのリボン".into());
        let type_jp = load_map("types");
        Self {
            species_jp,
            move_jp,
            item_jp,
            type_jp,
        }
    }

    fn sp(&self, sp_id: &str) -> String {
        self.species_jp
            .get(&toid(sp_id))
            .cloned()
            .unwrap_or_else(|| sp_id.to_string())
    }

    fn mv(&self, move_id: &str) -> String {
        let k = toid(move_id);
        let key = if k.starts_with("hiddenpower") {
            "hiddenpower"
        } else {
            k.as_str()
        };
        self.move_jp
            .get(key)
            .cloned()
            .unwrap_or_else(|| move_id.to_string())
    }

    fn item(&self, item_id: &str) -> String {
        let k = toid(item_id);
        if k.is_empty() {
            return String::new();
        }
        self.item_jp
            .get(&k)
            .cloned()
            .unwrap_or_else(|| item_id.to_string())
    }

    fn ty(&self, ty_name: &str) -> String {
        self.type_jp
            .get(&toid(ty_name))
            .cloned()
            .unwrap_or_else(|| ty_name.to_string())
    }
}

fn status_jp(st: Status) -> &'static str {
    match st {
        Status::None => "　",
        Status::Brn => "火傷",
        Status::Par => "麻痺",
        Status::Slp => "眠り",
        Status::Frz => "氷",
        Status::Psn | Status::Tox => "毒",
        Status::Fnt => "瀕死",
    }
}

fn stat_jp(stat: &str) -> &'static str {
    match stat {
        "atk" => "こうげき",
        "def" => "ぼうぎょ",
        "spa" => "とくこう",
        "spd" => "とくぼう",
        "spe" => "すばやさ",
        "accuracy" => "めいちゅうりつ",
        "evasion" => "かいひりつ",
        _ => "こうげき",
    }
}

fn gender_glyph(sp_id: &str, g: Gender) -> &'static str {
    if sp_id == "nidoranm" || sp_id == "nidoranf" {
        return "";
    }
    match g {
        Gender::M => "♂",
        Gender::F => "♀",
        Gender::N => "",
    }
}

// ---------------------------------------------------------------------------
// Chaos Configuration & Ground-Truth Snapshot Types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ChaosConfig {
    enabled: bool,
    stale_title_before_entry: bool,
    inject_waiting_pages: bool,
    inject_redirect_other: bool,
    inject_select_reject: bool,
    inject_battle_post_reject: bool,
    inject_stale_pdat: bool,
    inject_empty_pdat: bool,
    inject_llog_transient_fail: bool,
    inject_stale_llog: bool,
    inject_hostile_comments: bool,
    verify_reconnect: bool,
}

impl ChaosConfig {
    fn none() -> Self {
        Self {
            enabled: false,
            stale_title_before_entry: false,
            inject_waiting_pages: false,
            inject_redirect_other: false,
            inject_select_reject: false,
            inject_battle_post_reject: false,
            inject_stale_pdat: false,
            inject_empty_pdat: false,
            inject_llog_transient_fail: false,
            inject_stale_llog: false,
            inject_hostile_comments: false,
            verify_reconnect: true,
        }
    }

    fn full() -> Self {
        Self {
            enabled: true,
            stale_title_before_entry: true,
            inject_waiting_pages: true,
            inject_redirect_other: true,
            inject_select_reject: true,
            inject_battle_post_reject: true,
            inject_stale_pdat: true,
            inject_empty_pdat: true,
            inject_llog_transient_fail: true,
            inject_stale_llog: true,
            inject_hostile_comments: true,
            verify_reconnect: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PartyMonTruth {
    roster_slot: usize,
    species_id: String,
    level: u8,
    hp: i32,
    max_hp: i32,
    status: String,
    fainted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GroundTruthTurn {
    side: usize,
    turn: u16,
    now_token: String,
    phase: String,
    active_slot: usize,
    party: Vec<PartyMonTruth>,
    legal_move_ids: Vec<String>,
    has_legal_switch: bool,
    is_auto_move: bool,
    form_html: String,
    pdat_html: String,
    llog_html: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RecordedWire {
    seq: usize,
    side: usize,
    method: String,
    url: String,
    req_body: String,
    status_code: u16,
    location: String,
    html: String,
}

// ---------------------------------------------------------------------------
// Incremental PS Protocol -> Authentic Castle Japanese LLOG HTML Translator
// ---------------------------------------------------------------------------

struct LlogTranslator {
    players: [String; 2],
    rosters: [Vec<(String, u8, Gender, bool)>; 2],
    cur_hp: [Vec<i32>; 2],
    max_hp: [Vec<i32>; 2],
    active_slot: [Option<usize>; 2],
    header_html: String,
    lead_blocks: Vec<String>,
    turn_blocks: Vec<Vec<String>>,
    pending_turn_header: bool,
    log_cursor: usize,
    in_leads: bool,
    pending_sub_hit: bool,
    last_actor: Option<(usize, usize)>,
    last_move_id: Option<String>,
    pending_pain_split: Option<(usize, String, i32, i32)>,
    outcome_banner_html: Option<String>,
}

impl LlogTranslator {
    fn new(
        dex: &Dex,
        ja: &JaRenderVocab,
        players: [String; 2],
        battle: &Battle,
    ) -> Self {
        let mut rosters = [Vec::new(), Vec::new()];
        let mut cur_hp = [Vec::new(), Vec::new()];
        let mut max_hp = [Vec::new(), Vec::new()];
        for s in 0..2 {
            for p in &battle.sides[s].roster {
                let sp_id = dex.species.key(p.species).to_string();
                rosters[s].push((sp_id, p.level, p.gender, p.item.is_some()));
                cur_hp[s].push(p.maxhp);
                max_hp[s].push(p.maxhp);
            }
        }
        let render_cell = |side_roster: &[(String, u8, Gender, bool)]| -> String {
            let mut out = String::new();
            for (sp_id, lv, g, has_item) in side_roster {
                let sp_jp = ja.sp(sp_id);
                let gg = gender_glyph(sp_id, *g);
                let item_mark = if *has_item { "○" } else { "" };
                out.push_str(&format!(
                    "<TT>{sp_jp}{gg}<B> LV  {lv}</B>{item_mark}</TT><BR>\n"
                ));
            }
            out
        };
        let header_html = format!(
            "<html><head><meta Http-equiv=\"Content-Type\" Content=\"text/html;charset=EUC-JP\">\
            <title>PokemonBattleシミュレーター</title></head><body Bgcolor=\"snow\">\
            <CENTER><TABLE BORDER>\
            <TR><TD>{}</TD><TD ROWSPAN=\"2\" WIDTH=\"80\" ALIGN=\"center\"><B><FONT SIZE=+2 COLOR=\"Red\">ＶＳ</FONT></B></TD><TD>{}</TD></TR>\
            <TR><TD VALIGN=\"middle\">{}</TD><TD VALIGN=\"middle\">{}</TD></TR>\
            </TABLE></CENTER>\n",
            players[0],
            players[1],
            render_cell(&rosters[0]),
            render_cell(&rosters[1]),
        );

        Self {
            players,
            rosters,
            cur_hp,
            max_hp,
            active_slot: [None, None],
            header_html,
            lead_blocks: Vec::new(),
            turn_blocks: Vec::new(),
            pending_turn_header: false,
            log_cursor: 0,
            in_leads: true,
            pending_sub_hit: false,
            last_actor: None,
            last_move_id: None,
            pending_pain_split: None,
            outcome_banner_html: None,
        }
    }

    fn resolve_side_slot(&self, dex: &Dex, ident: &str, battle: &Battle) -> Option<(usize, usize)> {
        let trimmed = ident.trim();
        let side = if trimmed.starts_with("p1") {
            0
        } else if trimmed.starts_with("p2") {
            1
        } else {
            return None;
        };
        let name_part = trimmed
            .split_once(": ")
            .map(|(_, r)| r.trim())
            .unwrap_or("");
        let name_id = toid(name_part);
        // Prefer currently active slot if it matches name/species.
        if let Some(act) = self.active_slot[side] {
            let p = &battle.sides[side].roster[act];
            let sp_id = dex.species.key(p.base_species);
            if toid(p.name.as_str()) == name_id || sp_id == name_id {
                return Some((side, act));
            }
        }
        // Match against picked party first, then full roster.
        for &slot in &battle.sides[side].party {
            let idx = slot as usize;
            let p = &battle.sides[side].roster[idx];
            let sp_id = dex.species.key(p.base_species);
            if toid(p.name.as_str()) == name_id || sp_id == name_id {
                return Some((side, idx));
            }
        }
        for (idx, p) in battle.sides[side].roster.iter().enumerate() {
            let sp_id = dex.species.key(p.base_species);
            if toid(p.name.as_str()) == name_id || sp_id == name_id {
                return Some((side, idx));
            }
        }
        self.active_slot[side].map(|s| (side, s))
    }

    fn align(side: usize) -> &'static str {
        if side == 0 {
            "left"
        } else {
            "right"
        }
    }

    fn push_block(&mut self, block: String) {
        if self.in_leads {
            self.lead_blocks.push(block);
        } else {
            if self.pending_turn_header || self.turn_blocks.is_empty() {
                self.turn_blocks.push(Vec::new());
                self.pending_turn_header = false;
            }
            if let Some(cur) = self.turn_blocks.last_mut() {
                cur.push(block);
            }
        }
    }

    fn p_tag(&self, align_side: usize, owner_side: usize, body: &str) -> String {
        format!(
            "<P ALIGN=\"{}\"><IMG SRC=\"http://psense.lib.net/null.png\" width=1 height=1 ALT=\"{}の\">{body}</P>\n",
            Self::align(align_side),
            self.players[owner_side],
        )
    }

    fn parse_hp_num(hp_str: &str) -> Option<(i32, Option<i32>)> {
        let tok = hp_str.split_whitespace().next().unwrap_or("");
        if tok == "0" {
            return Some((0, None));
        }
        if let Some((a, b)) = tok.split_once('/') {
            Some((a.parse::<i32>().ok()?, b.parse::<i32>().ok()))
        } else {
            Some((tok.parse::<i32>().ok()?, None))
        }
    }

    fn sp_jp(&self, ja: &JaRenderVocab, side: usize, slot: usize) -> String {
        ja.sp(&self.rosters[side][slot].0)
    }

    /// Consume newly appended `battle.log` entries and translate them into authentic Castle LLOG blocks.
    fn ingest_battle_log(&mut self, dex: &Dex, ja: &JaRenderVocab, battle: &Battle) {
        while self.log_cursor < battle.log.len() {
            let line = battle.log[self.log_cursor].clone();
            self.log_cursor += 1;
            if !line.starts_with('|') {
                continue;
            }
            let parts: Vec<&str> = line.split('|').collect();
            let tag = *parts.get(1).unwrap_or(&"");
            if tag == "split" {
                // `|split|pX` is followed by secret line (with exact HP) then shared line (% HP).
                // Consume the exact-HP secret line next, and skip the duplicate shared line!
                if self.log_cursor + 1 < battle.log.len() {
                    let secret_line = battle.log[self.log_cursor].clone();
                    self.log_cursor += 2;
                    self.ingest_single_line(dex, ja, battle, &secret_line);
                }
                continue;
            }
            self.ingest_single_line(dex, ja, battle, &line);
        }
    }

    fn ingest_single_line(&mut self, dex: &Dex, ja: &JaRenderVocab, battle: &Battle, line: &str) {
        let parts: Vec<&str> = line.split('|').collect();
        let tag = *parts.get(1).unwrap_or(&"");
        match tag {
                "turn" => {
                    self.in_leads = false;
                    self.pending_turn_header = true;
                    self.last_actor = None;
                    self.last_move_id = None;
                }
                "switch" | "drag" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    self.active_slot[side] = Some(slot);
                    if let Some((hp, mhp)) = parts.get(4).and_then(|s| Self::parse_hp_num(s)) {
                        self.cur_hp[side][slot] = hp;
                        if let Some(m) = mhp {
                            self.max_hp[side][slot] = m;
                        }
                    }
                    let sp = self.sp_jp(ja, side, slot);
                    if tag == "drag" {
                        let block = self.p_tag(
                            1 - side,
                            1 - side,
                            &format!("<B>{sp}</B>が戦闘にひきずりだされた！"),
                        );
                        self.push_block(block);
                    } else {
                        let block = format!(
                            "<P ALIGN=\"{}\"><B>{}</B>は<B>{sp}</B>を繰り出した！</P><BR><BR>\n",
                            Self::align(side),
                            self.players[side]
                        );
                        self.push_block(block);
                    }
                }
                "move" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let move_raw = *parts.get(3).unwrap_or(&"");
                    let move_id = toid(move_raw);
                    let jp_mv = ja.mv(&move_id);
                    let sp = self.sp_jp(ja, side, slot);
                    let is_still = parts.iter().any(|&p| p == "[still]");
                    let from_caller = parts.iter().find_map(|p| p.strip_prefix("[from]move: "));
                    self.last_actor = Some((side, slot));
                    self.last_move_id = Some(move_id.clone());
                    self.pending_sub_hit = false;

                    if let Some(caller_raw) = from_caller {
                        let caller_id = toid(caller_raw);
                        if caller_id == "sleeptalk" || caller_id == "metronome" || caller_id == "mirrormove" {
                            // Castle prints the called move right after the caller's declaration.
                            let block = self.p_tag(side, side, &format!("<B>{sp}</B>の<B>{jp_mv}</B>！"));
                            self.push_block(block);
                            return;
                        }
                    }
                    if is_still {
                        let charge_line = match move_id.as_str() {
                            "fly" => format!("<B>{sp}</B>は空高く飛び上がった！"),
                            "dig" => format!("<B>{sp}</B>は穴を掘った！"),
                            "solarbeam" => format!("<B>{sp}</B>はひかりを吸収した！"),
                            "skullbash" => format!("<B>{sp}</B>は首をひっこめた！"),
                            "skyattack" => format!("<B>{sp}</B>は激しい光に包まれた！"),
                            "razorwind" => format!("<B>{sp}</B>のまわりを空気がうずまく！"),
                            _ => format!("<B>{sp}</B>の<B>{jp_mv}</B>！"),
                        };
                        let block = self.p_tag(side, side, &charge_line);
                        self.push_block(block);
                    } else {
                        let block = self.p_tag(side, side, &format!("<B>{sp}</B>の<B>{jp_mv}</B>！<BR>"));
                        self.push_block(block);
                    }
                }
                "-damage" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let Some((new_hp, mhp)) = parts.get(3).and_then(|s| Self::parse_hp_num(s))
                    else {
                        return;
                    };
                    if let Some(m) = mhp {
                        self.max_hp[side][slot] = m;
                    }
                    let old_hp = self.cur_hp[side][slot];
                    self.cur_hp[side][slot] = new_hp;
                    let sp = self.sp_jp(ja, side, slot);
                    let from = parts.iter().find_map(|p| p.strip_prefix("[from] ")).unwrap_or("");
                    let align_side = self.last_actor.map(|(s, _)| s).unwrap_or(side);

                    let prefix = match from {
                        "psn" => format!("<B>{sp}</B>は毒のダメージを受けている！<BR>"),
                        "brn" => format!("<B>{sp}</B>は火傷のダメージを受けている！<BR>"),
                        "Spikes" => format!("<B>{sp}</B>はまきびしのダメージをうけた！<BR>"),
                        "Sandstorm" => format!("<B>{sp}</B>はすなあらしのダメージを受けている！<BR>"),
                        "Recoil" => format!("<B>{sp}</B>は攻撃の反動をうけた！<BR>"),
                        "highjumpkick" => format!("<B>{sp}</B>はいきおいあまって地面に激突した！<BR>"),
                        "Curse" => format!("<B>{sp}</B>はのろわれている！<BR>"),
                        "Nightmare" => format!("<B>{sp}</B>はあくむにうなされている！<BR>"),
                        "Leech Seed" => format!("やどりぎが<B>{sp}</B>のたいりょくをうばう！<BR>"),
                        "confusion" => format!("<B>{sp}</B>はわけもわからず自分を攻撃した！<BR>"),
                        _ if from.starts_with("move: ") => {
                            let mv = toid(from.trim_start_matches("move: "));
                            if matches!(mv.as_str(), "wrap" | "bind" | "firespin" | "whirlpool" | "clamp") {
                                format!("<B>{sp}</B>はしめつけられている！<BR>")
                            } else {
                                String::new()
                            }
                        }
                        _ => String::new(),
                    };
                    let owner_align = if prefix.is_empty() { align_side } else { side };
                    let block = self.p_tag(
                        owner_align,
                        side,
                        &format!("{prefix}<B>{sp}</B>の HP {old_hp}→ {new_hp}"),
                    );
                    self.push_block(block);
                }
                "-heal" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let Some((new_hp, mhp)) = parts.get(3).and_then(|s| Self::parse_hp_num(s))
                    else {
                        return;
                    };
                    if let Some(m) = mhp {
                        self.max_hp[side][slot] = m;
                    }
                    let old_hp = self.cur_hp[side][slot];
                    self.cur_hp[side][slot] = new_hp;
                    let sp = self.sp_jp(ja, side, slot);
                    let from = parts.iter().find_map(|p| p.strip_prefix("[from] ")).unwrap_or("");
                    let prefix = if from == "item: Leftovers" {
                        format!("<B>{sp}</B>はたべのこしでＨＰを回復<BR>")
                    } else if let Some(item_name) = from.strip_prefix("item: ") {
                        let jp_it = ja.item(item_name);
                        format!("<B>{sp}</B>は<B>{jp_it}</B>でＨＰを回復した！<BR>")
                    } else if from == "drain" {
                        format!("<B>{sp}</B>は相手から体力を吸い取った！<BR>")
                    } else {
                        format!("<B>{sp}</B>はＨＰを回復した。<BR>")
                    };
                    let block = self.p_tag(
                        side,
                        side,
                        &format!("{prefix}<B>{sp}</B>の HP {old_hp}→ {new_hp}"),
                    );
                    self.push_block(block);
                }
                "-sethp" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    if let Some((new_hp, mhp)) = parts.get(3).and_then(|s| Self::parse_hp_num(s)) {
                        if let Some(m) = mhp {
                            self.max_hp[side][slot] = m;
                        }
                        let old_hp = self.cur_hp[side][slot];
                        self.cur_hp[side][slot] = new_hp;
                        let sp = self.sp_jp(ja, side, slot);
                        let from = parts.iter().find_map(|p| p.strip_prefix("[from] ")).unwrap_or("");
                        if from == "move: Pain Split" {
                            // Real PS.cgi emits Pain Split as ONE `<P>` block (Trap 11):
                            // actor HP first, target HP second.
                            if let Some((first_side, first_sp, f_old, f_new)) =
                                self.pending_pain_split.take()
                            {
                                let actor = self.last_actor.map(|(s, _)| s).unwrap_or(first_side);
                                let (a_sp, a_o, a_n, t_sp, t_o, t_n) = if first_side == actor {
                                    (first_sp, f_old, f_new, sp, old_hp, new_hp)
                                } else {
                                    (sp, old_hp, new_hp, first_sp, f_old, f_new)
                                };
                                let block = self.p_tag(
                                    actor,
                                    actor,
                                    &format!(
                                        "おたがいの体力をわかちあった！<BR>\
                                        <B>{a_sp}</B>の HP {a_o}→ {a_n}<BR>\
                                        <B>{t_sp}</B>の HP {t_o}→ {t_n}"
                                    ),
                                );
                                self.push_block(block);
                            } else {
                                self.pending_pain_split = Some((side, sp, old_hp, new_hp));
                            }
                        } else {
                            let block = self.p_tag(
                                side,
                                side,
                                &format!("<B>{sp}</B>の HP {old_hp}→ {new_hp}"),
                            );
                            self.push_block(block);
                        }
                    }
                }
                "faint" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    self.cur_hp[side][slot] = 0;
                    let sp = self.sp_jp(ja, side, slot);
                    let block = self.p_tag(side, side, &format!("<BR><B>{sp}</B>は倒れた。。"));
                    self.push_block(block);
                }
                "-status" => {
                    if parts.iter().any(|&p| p == "[silent]") {
                        return;
                    }
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let st = *parts.get(3).unwrap_or(&"");
                    let from = parts.iter().find_map(|p| p.strip_prefix("[from] ")).unwrap_or("");
                    let sp = self.sp_jp(ja, side, slot);
                    let msg = match (st, from) {
                        ("slp", "move: Rest") => format!("<B>{sp}</B>は眠りはじめた！"),
                        ("slp", _) => format!("<B>{sp}</B>は眠ってしまった！"),
                        ("par", _) => format!("<B>{sp}</B>は麻痺した！"),
                        ("brn", _) => format!("<B>{sp}</B>は火傷をおった！"),
                        ("frz", _) => format!("<B>{sp}</B>はこおりづけになった！"),
                        ("tox", _) => format!("<B>{sp}</B>は猛毒におかされた！"),
                        ("psn", _) => format!("<B>{sp}</B>は毒におかされた！"),
                        _ => return,
                    };
                    let block = self.p_tag(side, side, &msg);
                    self.push_block(block);
                }
                "-curestatus" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let st = *parts.get(3).unwrap_or(&"");
                    let sp = self.sp_jp(ja, side, slot);
                    // Only emit explicit wake/thaw (berry cures come via -enditem, Heal Bell via -cureteam).
                    let from = parts.iter().find_map(|p| p.strip_prefix("[from] ")).unwrap_or("");
                    if !from.is_empty() {
                        return;
                    }
                    let msg = match st {
                        "slp" => format!("<B>{sp}</B>は目を覚ました！"),
                        "frz" => format!("<B>{sp}</B>の氷がとけた！"),
                        _ => return,
                    };
                    let block = self.p_tag(side, side, &msg);
                    self.push_block(block);
                }
                "-cureteam" => {
                    if let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    {
                        let sp = self.sp_jp(ja, side, slot);
                        let block = self.p_tag(
                            side,
                            side,
                            &format!("<B>{sp}</B>のすずの音色が響き渡った！"),
                        );
                        self.push_block(block);
                    }
                }
                "-boost" | "-unboost" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let stat = *parts.get(3).unwrap_or(&"");
                    let amt = parts.get(4).and_then(|s| s.parse::<i8>().ok()).unwrap_or(1);
                    let sp = self.sp_jp(ja, side, slot);
                    let jp_st = stat_jp(stat);
                    let verb = if tag == "-boost" {
                        if amt >= 2 {
                            "ぐ〜んとあがった！"
                        } else {
                            "があがった！"
                        }
                    } else if amt >= 2 {
                        "がくっとさがった"
                    } else {
                        "がさがった"
                    };
                    let block = self.p_tag(side, side, &format!("<B>{sp}</B>の<B>{jp_st}</B>{verb}"));
                    self.push_block(block);
                }
                "-setboost" => {
                    if let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    {
                        let sp = self.sp_jp(ja, side, slot);
                        let block = self.p_tag(
                            side,
                            side,
                            &format!("<B>{sp}</B>はたいりょくを削ってこうげきを最大まであげた！"),
                        );
                        self.push_block(block);
                    }
                }
                "-clearallboost" => {
                    let align = self.last_actor.map(|(s, _)| s).unwrap_or(0);
                    let block = format!(
                        "<P ALIGN=\"{}\">すべての能力が元に戻った！</P>\n",
                        Self::align(align)
                    );
                    self.push_block(block);
                }
                "-weather" => {
                    let w = *parts.get(2).unwrap_or(&"");
                    let upkeep = parts.iter().any(|&p| p == "[upkeep]");
                    let text = match (w, upkeep) {
                        ("Sandstorm", false) => "すなあらしがふきはじめた！",
                        ("Sandstorm", true) => "すなあらしがふきあれる",
                        ("RainDance", false) => "大雨になった！",
                        ("RainDance", true) => "雨が降り続いている",
                        ("SunnyDay", false) => "日差しが強くなった！",
                        ("SunnyDay", true) => "日差しが強い",
                        ("none", _) => "すなあらしがおさまった！",
                        _ => return,
                    };
                    self.push_block(format!("<P ALIGN=\"center\">{text}</P>\n"));
                }
                "-sidestart" => {
                    let side_tok = *parts.get(2).unwrap_or(&"");
                    let side = if side_tok.starts_with("p2") { 1 } else { 0 };
                    let cond = *parts.get(3).unwrap_or(&"");
                    let cond_id = toid(cond.strip_prefix("move: ").unwrap_or(cond));
                    let actor_side = self.last_actor.map(|(s, _)| s).unwrap_or(side);
                    let act_sp = self
                        .active_slot[actor_side]
                        .map(|sl| self.sp_jp(ja, actor_side, sl))
                        .unwrap_or_default();
                    let (owner, msg) = match cond_id.as_str() {
                        "reflect" => (side, format!("<B>{act_sp}</B>は物理攻撃に強くなった。")),
                        "lightscreen" => (side, format!("<B>{act_sp}</B>は特殊攻撃に強くなった。")),
                        "spikes" => (actor_side, format!("<B>{act_sp}</B>はまきびしをまいた！")),
                        "safeguard" => (side, format!("<B>{act_sp}</B>は神秘のベールに包まれた！")),
                        "mist" => (side, format!("<B>{act_sp}</B>は白い霧に包まれた！")),
                        _ => return,
                    };
                    let block = self.p_tag(owner, owner, &msg);
                    self.push_block(block);
                }
                "-sideend" => {
                    let side_tok = *parts.get(2).unwrap_or(&"");
                    let side = if side_tok.starts_with("p2") { 1 } else { 0 };
                    let cond = *parts.get(3).unwrap_or(&"");
                    let cond_id = toid(cond.strip_prefix("move: ").unwrap_or(cond));
                    let jp_cond = match cond_id.as_str() {
                        "reflect" => "リフレクター",
                        "lightscreen" => "ひかりのかべ",
                        "safeguard" => "しんぴのまもり",
                        "mist" => "しろいきり",
                        "spikes" => {
                            if let Some(act) = self.active_slot[side] {
                                let sp = self.sp_jp(ja, side, act);
                                let block = self.p_tag(
                                    side,
                                    side,
                                    &format!("<B>{sp}</B>はまきびしの攻撃から解放された！"),
                                );
                                self.push_block(block);
                            }
                            return;
                        }
                        _ => return,
                    };
                    let block = self.p_tag(side, side, &format!("{jp_cond}の効果がきれた！"));
                    self.push_block(block);
                }
                "-start" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let eff = *parts.get(3).unwrap_or(&"");
                    let sp = self.sp_jp(ja, side, slot);
                    let msg = if eff == "confusion" {
                        format!("<B>{sp}</B>は混乱した！")
                    } else if eff == "Substitute" {
                        format!("<B>{sp}</B>は分身をつくりだした！")
                    } else if eff == "move: Leech Seed" {
                        format!("<B>{sp}</B>にたねをうえつけた！")
                    } else if eff == "Curse" {
                        let a_side = 1 - side;
                        let a_sp = self
                            .active_slot[a_side]
                            .map(|sl| self.sp_jp(ja, a_side, sl))
                            .unwrap_or_default();
                        let block = self.p_tag(
                            a_side,
                            a_side,
                            &format!("<B>{a_sp}</B>はたいりょくを削って相手にのろいをかけた！"),
                        );
                        self.push_block(block);
                        return;
                    } else if eff == "Nightmare" {
                        format!("<B>{sp}</B>はあくむをみはじめた！")
                    } else if eff == "Encore" {
                        let a_side = 1 - side;
                        let block = self.p_tag(a_side, a_side, &format!("<B>{sp}</B>はアンコールをうけた！"));
                        self.push_block(block);
                        return;
                    } else if eff == "Disable" {
                        let a_side = 1 - side;
                        let a_sp = self
                            .active_slot[a_side]
                            .map(|sl| self.sp_jp(ja, a_side, sl))
                            .unwrap_or_default();
                        let mv = ja.mv(parts.get(4).unwrap_or(&""));
                        let block = self.p_tag(
                            a_side,
                            a_side,
                            &format!("<B>{a_sp}</B>は<B>{sp}</B>の<B>{mv}</B>を封じた！"),
                        );
                        self.push_block(block);
                        return;
                    } else if eff == "Attract" {
                        format!("<B>{sp}</B>はメロメロになった！")
                    } else if eff == "move: Focus Energy" {
                        format!("<B>{sp}</B>ははりきっている！")
                    } else if let Some(perish_n) = eff.strip_prefix("perish") {
                        format!("<B>{sp}</B>のほろびのカウントが{perish_n}になった！")
                    } else if eff == "typechange" {
                        let jp_t = ja.ty(parts.get(4).unwrap_or(&"Normal"));
                        format!("<B>{sp}</B>は{jp_t}タイプを自分に貼り付けた！")
                    } else if eff == "Mimic" {
                        let mv = ja.mv(parts.get(4).unwrap_or(&""));
                        format!("<B>{sp}</B>は<B>{mv}</B>を覚えた！")
                    } else {
                        return;
                    };
                    let block = self.p_tag(side, side, &msg);
                    self.push_block(block);
                }
                "-end" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let eff = *parts.get(3).unwrap_or(&"");
                    let sp = self.sp_jp(ja, side, slot);
                    let msg = match eff {
                        "confusion" => format!("<B>{sp}</B>は正気に戻った！"),
                        "Substitute" => format!("<B>{sp}</B>の分身はきえてしまった！"),
                        "Encore" => format!("<B>{sp}</B>のアンコール状態がとけた。"),
                        "Disable" => format!("<B>{sp}</B>のかなしばりがとけた！"),
                        _ => return,
                    };
                    let block = self.p_tag(side, side, &msg);
                    self.push_block(block);
                }
                "-activate" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let eff = *parts.get(3).unwrap_or(&"");
                    let sp = self.sp_jp(ja, side, slot);
                    let msg = match eff {
                        "confusion" => format!("<B>{sp}</B>は混乱している"),
                        "Substitute" => {
                            self.pending_sub_hit = true;
                            format!("<B>{sp}</B>にかわって分身が攻撃を受けた！")
                        }
                        "Protect" => format!("<B>{sp}</B>はまもっている！"),
                        "Endure" => format!("<B>{sp}</B>はこらえている！"),
                        "item: Focus Band" => format!("<B>{sp}</B>はきあいのハチマキで持ちこたえた！"),
                        "move: Destiny Bond" => format!("<B>{sp}</B>は相手をみちづれにした！"),
                        "move: Sketch" => {
                            let mv = ja.mv(parts.get(4).unwrap_or(&""));
                            format!("<B>{sp}</B>は<B>{mv}</B>をスケッチした！")
                        }
                        _ if eff.starts_with("trapped") => {
                            format!("<B>{sp}</B>はもうにげられない！")
                        }
                        _ => return,
                    };
                    let block = self.p_tag(side, side, &msg);
                    self.push_block(block);
                }
                "-singleturn" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let eff = *parts.get(3).unwrap_or(&"");
                    let sp = self.sp_jp(ja, side, slot);
                    let msg = match eff {
                        "Protect" => format!("<B>{sp}</B>はまもりの体勢にはいった！"),
                        "Endure" => format!("<B>{sp}</B>はこらえる体勢にはいった！"),
                        _ => return,
                    };
                    let block = self.p_tag(side, side, &msg);
                    self.push_block(block);
                }
                "-singlemove" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    if parts.get(3).copied() == Some("Destiny Bond") {
                        let sp = self.sp_jp(ja, side, slot);
                        let block = self.p_tag(side, side, &format!("<B>{sp}</B>は相手をみちづれにしようとしている。"));
                        self.push_block(block);
                    }
                }
                "-transform" => {
                    if let (Some((side, slot)), Some((tside, tslot))) = (
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle),
                        self.resolve_side_slot(dex, parts.get(3).unwrap_or(&""), battle),
                    ) {
                        let sp = self.sp_jp(ja, side, slot);
                        let tsp = self.sp_jp(ja, tside, tslot);
                        let block = self.p_tag(side, side, &format!("<B>{sp}</B>は<B>{tsp}</B>にへんしんした！"));
                        self.push_block(block);
                    }
                }
                "-item" => {
                    if let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    {
                        let item_raw = *parts.get(3).unwrap_or(&"");
                        let from = parts.iter().find_map(|p| p.strip_prefix("[from] ")).unwrap_or("");
                        if from == "move: Thief" {
                            let sp = self.sp_jp(ja, side, slot);
                            let jp_it = ja.item(item_raw);
                            let block = self.p_tag(
                                side,
                                side,
                                &format!("<B>{sp}</B>は相手から<B>{jp_it}</B>を奪った！"),
                            );
                            self.push_block(block);
                        }
                    }
                }
                "-enditem" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let item_raw = *parts.get(3).unwrap_or(&"");
                    let item_id = toid(item_raw);
                    let jp_it = ja.item(&item_id);
                    let sp = self.sp_jp(ja, side, slot);
                    if item_id == "berserkgene" {
                        let block = self.p_tag(
                            side,
                            side,
                            &format!("<B>{sp}</B>のはかいのいでんしがさどうした！"),
                        );
                        self.push_block(block);
                        return;
                    }
                    let msg = match item_id.as_str() {
                        "mintberry" => format!("<B>{sp}</B>は<B>{jp_it}</B>でめをさました！"),
                        "przcureberry" => format!("<B>{sp}</B>は<B>{jp_it}</B>でまひをなおした！"),
                        "psncureberry" => format!("<B>{sp}</B>は<B>{jp_it}</B>でどくをなおした！"),
                        "burntberry" => format!("<B>{sp}</B>は<B>{jp_it}</B>でやけどをなおした！"),
                        "iceberry" => format!("<B>{sp}</B>は<B>{jp_it}</B>でこおりをとかした！"),
                        "bitterberry" => format!("<B>{sp}</B>は<B>{jp_it}</B>でこんらんを回復した！"),
                        "mysteryberry" => format!("<B>{sp}</B>は<B>{jp_it}</B>でＰＰを回復した！"),
                        "miracleberry" => {
                            // Infer cure type from the following battle state (generic status cure).
                            format!("<B>{sp}</B>は<B>{jp_it}</B>でめをさました！")
                        }
                        _ => return,
                    };
                    let block = self.p_tag(side, side, &msg);
                    self.push_block(block);
                }
                "cant" => {
                    let Some((side, slot)) =
                        self.resolve_side_slot(dex, parts.get(2).unwrap_or(&""), battle)
                    else {
                        return;
                    };
                    let reason = *parts.get(3).unwrap_or(&"");
                    let sp = self.sp_jp(ja, side, slot);
                    let msg = match reason {
                        "slp" => format!("<B>{sp}</B>はぐうぐう眠っている"),
                        "par" => format!("<B>{sp}</B>はからだが痺れて動けない！"),
                        "frz" => format!("<B>{sp}</B>は凍っていて動けない！"),
                        "flinch" => format!("<B>{sp}</B>はひるんだ！"),
                        "recharge" => format!("<B>{sp}</B>は反動で動けない！"),
                        "Attract" => format!("<B>{sp}</B>はメロメロで技がだせなかった！"),
                        "Disable" => format!("<B>{sp}</B>は封じられている！"),
                        _ => return,
                    };
                    let block = self.p_tag(side, side, &msg);
                    self.push_block(block);
                }
                "-crit" => {
                    let align = self.last_actor.map(|(s, _)| s).unwrap_or(0);
                    self.push_block(format!("<P ALIGN=\"{}\">急所にあたった！</P>\n", Self::align(align)));
                }
                "-supereffective" => {
                    let align = self.last_actor.map(|(s, _)| s).unwrap_or(0);
                    self.push_block(format!("<P ALIGN=\"{}\">効果抜群だ！</P>\n", Self::align(align)));
                }
                "-resisted" => {
                    let align = self.last_actor.map(|(s, _)| s).unwrap_or(0);
                    self.push_block(format!("<P ALIGN=\"{}\">効果はイマイチのようだ…</P>\n", Self::align(align)));
                }
                "-immune" => {
                    let align = self.last_actor.map(|(s, _)| s).unwrap_or(0);
                    let tgt = 1 - align;
                    let tsp = self
                        .active_slot[tgt]
                        .map(|sl| self.sp_jp(ja, tgt, sl))
                        .unwrap_or_default();
                    self.push_block(format!(
                        "<P ALIGN=\"{}\"><B>{tsp}</B>には効果がないようだ・・</P>\n",
                        Self::align(align)
                    ));
                }
                "-miss" => {
                    let align = self.last_actor.map(|(s, _)| s).unwrap_or(0);
                    self.push_block(format!("<P ALIGN=\"{}\">攻撃ははずれた！</P>\n", Self::align(align)));
                }
                "-fail" => {
                    let align = self.last_actor.map(|(s, _)| s).unwrap_or(0);
                    self.push_block(format!("<P ALIGN=\"{}\">しかし、うまくきまらなかった！</P>\n", Self::align(align)));
                }
                "-fieldactivate" => {
                    if parts.get(2).copied() == Some("move: Perish Song") {
                        self.push_block(
                            "<P ALIGN=\"center\">おたがいのポケモンは3ターン後にほろんでしまう！</P>\n"
                                .to_string(),
                        );
                    }
                }
                _ => {}
            }
    }

    fn set_outcome_banner(&mut self, outcome: Outcome) {
        let banner = match outcome {
            Outcome::P1Win => format!(
                "<CENTER><FONT SIZE=+3 COLOR=\"GoldenRod\">{} WIN!</FONT></CENTER>",
                self.players[0]
            ),
            Outcome::P2Win => format!(
                "<CENTER><FONT SIZE=+3 COLOR=\"GoldenRod\">{} WIN!</FONT></CENTER>",
                self.players[1]
            ),
            Outcome::Tie => {
                "<CENTER><FONT SIZE=+3 COLOR=\"black\">DRAW!</FONT></CENTER>".to_string()
            }
        };
        self.outcome_banner_html = Some(banner);
    }

    fn render_llog_html(&self, live_footer: bool) -> String {
        let mut out = self.header_html.clone();
        out.push_str("<BR><CENTER><HR WIDTH=\"83%\"><CENTER><BR><BR>\n");
        for b in &self.lead_blocks {
            out.push_str(b);
        }
        for tb in &self.turn_blocks {
            out.push_str("<BR><CENTER><HR WIDTH=\"83%\"><CENTER><BR><BR>\n");
            for b in tb {
                out.push_str(b);
            }
        }
        if let Some(ref banner) = self.outcome_banner_html {
            out.push_str("<BR><HR>");
            out.push_str(banner);
            out.push_str(
                "<P ALIGN=\"right\"><A HREF=\"ps.html\">戻る</A></P></body></html>",
            );
        } else if live_footer {
            out.push_str(
                "<p Align=\"right\"><a Href=\"PS.cgi?ACTION=PDAT\">データ</a>／<a Href=\"PS.cgi?ACTION=SLOG\">戻る</a></p></body></html>",
            );
        } else {
            out.push_str("</body></html>");
        }
        out
    }
}

// ---------------------------------------------------------------------------
// In-Memory VirtualCastleServer (`TwinRoom` + `TwinTransport`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RoomStage {
    Empty,
    P1Waiting,
    PreviewCheck,
    Battle,
    Finished(Outcome),
}

struct SideConn {
    name: String,
    pass: String,
    pd0_set: bool,
    pdinput_done: bool,
    preview_checked: Option<[usize; 3]>,
    preview_confirmed: bool,
    submitted_choice: Option<SearchChoice>,
    option_map: HashMap<String, SearchChoice>,
    expected_now: String,
    expected_phase: TurnPhase,
    // Chaos one-shot / stateful injectors
    injected_stale_title: bool,
    injected_waiting_select: bool,
    injected_select_reject: bool,
    injected_redirect: bool,
    injected_battle_reject_count: u32,
    llog_fail_budget: u32,
    stale_llog_budget: u32,
    prev_pdat_html: Option<String>,
    prev_llog_html: Option<String>,
    truth_log: Vec<GroundTruthTurn>,
}

impl SideConn {
    fn new(name: String) -> Self {
        Self {
            name,
            pass: String::new(),
            pd0_set: false,
            pdinput_done: false,
            preview_checked: None,
            preview_confirmed: false,
            submitted_choice: None,
            option_map: HashMap::new(),
            expected_now: String::new(),
            expected_phase: TurnPhase::Input,
            injected_stale_title: false,
            injected_waiting_select: false,
            injected_select_reject: false,
            injected_redirect: false,
            injected_battle_reject_count: 0,
            llog_fail_budget: 0,
            stale_llog_budget: 0,
            prev_pdat_html: None,
            prev_llog_html: None,
            truth_log: Vec::new(),
        }
    }
}

struct TwinRoom {
    dex: Arc<Dex>,
    ja: Arc<JaRenderVocab>,
    battle: Battle,
    lturn: u16,
    stage: RoomStage,
    sides: [SideConn; 2],
    llog: LlogTranslator,
    chaos: ChaosConfig,
    rng: Rng,
    turn_epoch: u64,
    aborted: bool,
    errors: Vec<String>,
}

impl TwinRoom {
    fn new(
        dex: Arc<Dex>,
        ja: Arc<JaRenderVocab>,
        p1_name: String,
        p2_name: String,
        p1_sets: &[PokemonSet],
        p2_sets: &[PokemonSet],
        lturn: u16,
        seed: u64,
        chaos: ChaosConfig,
    ) -> Result<Self, String> {
        let ruleset = if lturn == 0 {
            Ruleset::castle_free()
        } else {
            Ruleset::CastlePbs(CastleOverlayConfig {
                turn_limit: Some(lturn),
                ..CastleOverlayConfig::free()
            })
        };
        let s1 = (seed & 0xffff) as u16;
        let s2 = ((seed >> 16) & 0xffff) as u16;
        let s3 = ((seed >> 32) & 0xffff) as u16;
        let s4 = ((seed >> 48) & 0xffff) as u16;
        let prng_str = format!("{s1},{s2},{s3},{s4}");
        let battle = Battle::from_fixture_with_ruleset(&dex, &prng_str, p1_sets, p2_sets, ruleset)
            .map_err(|e| format!("Battle::from_fixture_with_ruleset: {e:?}"))?;
        let llog = LlogTranslator::new(&dex, &ja, [p1_name.clone(), p2_name.clone()], &battle);
        Ok(Self {
            dex,
            ja,
            battle,
            lturn,
            stage: RoomStage::Empty,
            sides: [SideConn::new(p1_name), SideConn::new(p2_name)],
            llog,
            chaos,
            rng: Rng::new(seed ^ 0x517c_c1b7_2722_0a95),
            turn_epoch: 0,
            aborted: false,
            errors: Vec::new(),
        })
    }

    fn maybe_comment(&mut self) -> &'static str {
        if self.chaos.inject_hostile_comments && self.rng.chance(1, 3) {
            HOSTILE_COMMENT
        } else {
            ""
        }
    }

    fn render_entry_html(&mut self, occupied: bool) -> String {
        let cmt = self.maybe_comment();
        if occupied {
            format!(
                "<html><head><title>PokemonBattleシミュレータ</title></head><body BgColor=\"snow\">\
                {cmt}<font>{}さんがエントリーしています。</font>\
                <p>最大ターン: {}</p>\
                <form Action=\"PS.cgi\" Method=\"post\">\
                <input Type=\"hidden\" Name=\"ACTION\" Value=\"ENTORY\">\
                <input Name=\"NAME\"><input Name=\"PASS\">\
                <input Type=\"hidden\" Name=\"L_TURN\" Value=\"{}\">\
                <input Type=\"submit\" Value=\"エントリー\"></form></body></html>",
                self.sides[0].name, self.lturn, self.lturn
            )
        } else {
            format!(
                "<html><head><title>PokemonBattleシミュレータ</title></head><body BgColor=\"snow\">\
                {cmt}<form Action=\"PS.cgi\" Method=\"post\">\
                <input Type=\"hidden\" Name=\"ACTION\" Value=\"ENTORY\">\
                <input Name=\"NAME\"><input Name=\"PASS\"><input Name=\"MSG\">\
                <input Name=\"L_TURN\" Value=\"0\"><input Name=\"TLIMIT\" Value=\"0\">\
                <input Type=\"submit\" Value=\"エントリー\"></form></body></html>"
            )
        }
    }

    fn render_check_html(&mut self, side: usize) -> String {
        let cmt = self.maybe_comment();
        let render_cell = |s: usize| -> String {
            let mut out = String::new();
            for p in &self.battle.sides[s].roster {
                let sp_id = self.dex.species.key(p.species);
                let sp_jp = self.ja.sp(sp_id);
                let gg = gender_glyph(sp_id, p.gender);
                let item_mark = if p.item.is_some() { "◯" } else { "" };
                out.push_str(&format!(
                    "<tt>{sp_jp}{gg}<b> LV {}</b>{item_mark}</tt><br>\n",
                    p.level
                ));
            }
            out
        };
        let mut form_rows = String::new();
        for (i, p) in self.battle.sides[side].roster.iter().enumerate() {
            let sp_jp = self.ja.sp(self.dex.species.key(p.species));
            let k = i + 1;
            form_rows.push_str(&format!(
                "<input Type=\"radio\" Name=\"SENTE\" Value=\"{k}\">\
                <input Type=\"Checkbox\" Name=\"P{k}\" Value=\"1\">{sp_jp}<BR>\n"
            ));
        }
        format!(
            "<html><head><title>PokemonBattleシミュレータ</title></head><body BgColor=\"snow\">\
            {cmt}<h1 Style=\"COLOR:Goldenrod\">ポケモン選択</h1>\
            <p>ターン制限: {}</p>\
            <center><table BORDER>\
            <tr><td>{}</td><td ROWSPAN=\"2\" WIDTH=\"80\">　</td><td>{}</td></tr>\
            <tr><td VAlign=\"middle\">{}</td><td VAlign=\"middle\">{}</td></tr>\
            </table></center>\
            <form Action=\"PS.cgi\" Method=\"post\">\
            <input Type=\"hidden\" Name=\"ACTION\" Value=\"CHECK\">\
            {form_rows}\
            <input Type=\"submit\" Value=\"送信\"></form></body></html>",
            self.lturn,
            self.sides[0].name,
            self.sides[1].name,
            render_cell(0),
            render_cell(1),
        )
    }

    fn render_pdat_row(&self, side: usize, slot: usize) -> String {
        let p = &self.battle.sides[side].roster[slot];
        let sp_id = self.dex.species.key(p.base_species);
        let sp_jp = self.ja.sp(sp_id);
        let gg = gender_glyph(sp_id, p.gender);
        let hp_str = format!("{}／{}", p.hp, p.maxhp);
        let st_str = if p.fainted || p.hp <= 0 {
            "瀕死"
        } else {
            status_jp(p.status)
        };
        let mut mv_cells = String::new();
        for i in 0..4 {
            if let Some(ms) = p.move_slots.iter().nth(i) {
                let mid = self.dex.moves.key(ms.id);
                let jp = self.ja.mv(mid);
                mv_cells.push_str(&format!("<TD ALIGN=\"center\">{jp}({})</TD>", ms.pp));
            } else {
                mv_cells.push_str("<TD ALIGN=\"center\"></TD>");
            }
        }
        let item_jp = p
            .item
            .map(|id| self.ja.item(self.dex.items.key(id)))
            .unwrap_or_default();
        format!(
            "<TR><TD ALIGN=\"right\">{}</TD><TD ALIGN=\"center\">{sp_jp}{gg}</TD>\
            <TD ALIGN=\"center\">{hp_str}</TD><TD ALIGN=\"center\">{st_str}</TD>\
            {mv_cells}<TD ALIGN=\"center\">{item_jp}</TD></TR>\n",
            p.level
        )
    }

    fn render_select_html(&mut self, side: usize, picked: [usize; 3]) -> String {
        let cmt = self.maybe_comment();
        let mut rows = String::new();
        for &slot in &picked {
            rows.push_str(&self.render_pdat_row(side, slot));
        }
        let sente = picked[0] + 1;
        let b1 = picked[1] + 1;
        let b2 = picked[2] + 1;
        format!(
            "<html><head><title>PokemonBattleシミュレータ</title></head><body BgColor=\"snow\">\
            {cmt}<font Size=+2 Color=\"GoldenRod\">選択確認</font>\
            <table BORDER><tr Align=\"center\"><td>ＬＶ</td><td>種族</td><td>ＨＰ</td><td>状態</td>\
            <td>技１</td><td>技２</td><td>技３</td><td>技４</td><td>持ち物</td></tr>\
            {rows}</TABLE>\
            <FORM ACTION=\"PS.cgi\" METHOD=\"POST\">\
            <INPUT TYPE=\"hidden\" NAME=\"ACTION\" VALUE=\"SELECT\">\
            <input Type=\"hidden\" Name=\"SENTE\" Value=\"{sente}\">\
            <input Type=\"hidden\" Name=\"P{b1}\" Value=\"1\">\
            <input Type=\"hidden\" Name=\"P{b2}\" Value=\"1\">\
            <input Type=\"submit\" Value=\"OK\"></form>\
            <form Action=\"PS.cgi\"><input Type=\"submit\" Value=\"CANCEL\"></form>\
            </body></html>"
        )
    }

    fn render_pdat_html(&self, side: usize) -> String {
        let foe_rem = self.battle.sides[1 - side]
            .party
            .iter()
            .filter(|&&slot| {
                let p = &self.battle.sides[1 - side].roster[slot as usize];
                !p.fainted && p.hp > 0
            })
            .count();
        let mut rows = String::new();
        for &slot in &self.battle.sides[side].party {
            rows.push_str(&self.render_pdat_row(side, slot as usize));
        }
        format!(
            "<html><head><title>PokemonBattleシミュレーター TURN-{}</title></head>\
            <body BgColor=\"snow\">\
            <table><tr><td><font Size=\"+2\" Color=\"GOLDENROD\">手持ちステータス一覧</font></td>\
            <td Align=\"right\">相手の残り：{foe_rem}</td></tr></table>\
            <table BORDER><tr Align=\"center\"><td>ＬＶ</td><td>種族</td><td>ＨＰ</td><td>状態</td>\
            <td>技１</td><td>技２</td><td>技３</td><td>技４</><td>持ち物</td></rt>\
            {rows}</table>\
            <p Align=\"right\"><a Href=\"PS.cgi?ACTION=SLOG\">戻る</a></p></body></html>",
            self.battle.turn.saturating_sub(1)
        )
    }

    fn render_battle_turn_html(&mut self, side: usize) -> String {
        let cmt = self.maybe_comment();
        let legal = self.battle.legal_choices(&self.dex, side);
        let req = self.battle.sides[side].request_state();
        let active_id = self.battle.active_id(side);
        let active_fainted = active_id.is_some_and(|id| self.battle.poke(id).fainted);

        let phase = match req {
            Some(RequestKind::Switch) => {
                if active_fainted {
                    TurnPhase::Change
                } else {
                    TurnPhase::Batonn
                }
            }
            _ => TurnPhase::Input,
        };

        let turn_0based = self.battle.turn.saturating_sub(1);
        let now_token = if !phase.is_force_switch() && turn_0based == 0 {
            String::new()
        } else {
            turn_0based.to_string()
        };

        let mut option_map: HashMap<String, SearchChoice> = HashMap::new();
        let mut options_html = String::new();
        let mut legal_move_ids = Vec::new();
        let mut has_legal_switch = false;
        let mut is_auto_move = false;

        let party: Vec<usize> = self.battle.sides[side]
            .party
            .iter()
            .map(|&s| s as usize)
            .collect();
        let picked_order = self.sides[side]
            .preview_checked
            .unwrap_or([party[0], party[1], party[2]]);

        if phase == TurnPhase::Input {
            let move_choices: Vec<_> = legal
                .iter()
                .filter_map(|c| match *c {
                    SearchChoice::Move(mid) => Some(mid),
                    _ => None,
                })
                .collect();
            let is_locked_or_struggle = active_id.is_some_and(|id| {
                let locked = self.battle.get_locked_move(&self.dex, id).is_some()
                    || self.battle.get_semi_locked_move(&self.dex, id).is_some();
                let struggle_only = move_choices.len() == 1
                    && self.dex.moves.key(move_choices[0]) == "struggle";
                locked || struggle_only
            });
            let active_poke = active_id.map(|id| self.battle.poke(id));

            if is_locked_or_struggle && !move_choices.is_empty() {
                is_auto_move = true;
                let mid = move_choices[0];
                legal_move_ids.push(self.dex.moves.key(mid).to_string());
                option_map.insert("A".to_string(), SearchChoice::Move(mid));
                options_html.push_str("<option Value=\"A\">たたかう\n");
            } else if let Some(ap) = active_poke {
                for (m_idx, ms) in ap.move_slots.iter().enumerate() {
                    let mid_str = self.dex.moves.key(ms.id);
                    let is_legal = move_choices.contains(&ms.id);
                    let jp = self.ja.mv(mid_str);
                    if is_legal {
                        let val = format!("W{}", m_idx + 1);
                        legal_move_ids.push(mid_str.to_string());
                        option_map.insert(val.clone(), SearchChoice::Move(ms.id));
                        options_html.push_str(&format!(
                            "<option Value=\"{val}\">{jp} [{}]\n",
                            ms.pp.max(1)
                        ));
                    } else if ms.pp == 0 {
                        // Show 0-PP disabled move just like real PS.cgi sometimes does.
                        let val = format!("W{}", m_idx + 1);
                        options_html.push_str(&format!("<option Value=\"{val}\">{jp} [0]\n"));
                    }
                }
            }
        }

        // Render legal switch options (`C1..C3` indexed by picked_order position, matching real PS.cgi).
        for c in &legal {
            if let SearchChoice::Switch(pos_1based) = *c {
                let pos_idx = (pos_1based as usize).saturating_sub(1);
                if let Some(&roster_slot) = party.get(pos_idx) {
                    let p = &self.battle.sides[side].roster[roster_slot];
                    let c_idx = picked_order
                        .iter()
                        .position(|&s| s == roster_slot)
                        .unwrap_or(pos_idx);
                    let val = format!("C{}", c_idx + 1);
                    let sp_id = self.dex.species.key(p.base_species);
                    let sp_jp = self.ja.sp(sp_id);
                    let st_suffix = if p.status != Status::None {
                        if phase == TurnPhase::Input {
                            "●"
                        } else {
                            status_jp(p.status)
                        }
                    } else {
                        ""
                    };
                    has_legal_switch = true;
                    option_map.insert(val.clone(), *c);
                    options_html.push_str(&format!(
                        "<option Value=\"{val}\">{sp_jp} [{}/{}]{st_suffix}\n",
                        p.hp, p.maxhp
                    ));
                }
            }
        }

        // Build top active status table (for INPUT; real CHANGE/BATONN omits top table or shows fainted).
        let active_summary = |s: usize| -> (String, String, String) {
            if let Some(aid) = self.battle.active_id(s) {
                let p = self.battle.poke(aid);
                let sp_id = self.dex.species.key(p.base_species);
                let sp_jp = self.ja.sp(sp_id);
                let gg = gender_glyph(sp_id, p.gender);
                let st = if p.fainted || p.hp <= 0 {
                    "瀕死"
                } else {
                    status_jp(p.status)
                };
                (
                    format!("{sp_jp}{gg} L{}", p.level),
                    format!("ＨＰ {}/{}", p.hp, p.maxhp),
                    st.to_string(),
                )
            } else {
                ("　".into(), "　".into(), "　".into())
            }
        };

        let html = if phase.is_force_switch() {
            format!(
                "<html><head><title>PokemonBattleシミュレーター TURN-{turn_0based}</title></head>\
                <body BgColor=\"snow\">{cmt}<br>\
                次に出すポケモンを選んでください。<br><center>\
                <form Action=\"PS.cgi\" Method=\"post\">\
                <input Type=\"hidden\" NAME=\"ACTION\" VALUE=\"{}\">\
                <input Type=\"hidden\" name=\"NOW\" value=\"{now_token}\">\
                <SELECT NAME=\"MOVE\">\n{options_html}</select>\
                <input Type=\"submit\" Value=\"交換\"></form></center></body></html>",
                phase.action_name()
            )
        } else {
            let (n0, hp0, st0) = active_summary(0);
            let (n1, hp1, st1) = active_summary(1);
            format!(
                "<html><head><title>PokemonBattleシミュレーター TURN-{turn_0based}</title></head>\
                <body BgColor=\"snow\">{cmt}\
                <table BORDER Width=\"100%\">\
                <tr><td NOWRAP Width=\"150\" Align=\"center\">{}</td>\
                <td Rowspan=\"4\" WIDTH=\"100%\" Align=\"center\">\
                <form Action=\"PS.cgi\" Method=\"post\">\
                <input Type=\"hidden\" Name=\"ACTION\" Value=\"INPUT\">\
                <input Type=\"hidden\" Name=\"NOW\" Value=\"{now_token}\">\
                <select Name=\"MOVE\">\n{options_html}</select>\
                <input Type=\"submit\" Value=\"決定\"></form></td>\
                <td NOWRAP Width=\"150\" Align=\"center\">{}</td></tr>\
                <tr><td Align=\"center\">{n0}</td><td Align=\"center\">{n1}</td></tr>\
                <tr><td Align=\"center\">{hp0}</td><td Align=\"center\">{hp1}</td></tr>\
                <tr><td Align=\"center\">{st0}</td><td Align=\"center\">{st1}</td></tr>\
                </table>\
                <p Align=\"right\"><a Href=\"PS.cgi?ACTION=PDAT\">データ</a>／\
                <a Href=\"PS.cgi?ACTION=LLOG\">ログを見る</a></p></body></html>",
                self.sides[0].name, self.sides[1].name
            )
        };

        // Snapshot ground truth for this turn BEFORE storing new `prev_pdat_html`.
        let pdat_fresh = self.render_pdat_html(side);
        let llog_fresh = self.llog.render_llog_html(true);
        let party_truth: Vec<PartyMonTruth> = party
            .iter()
            .map(|&slot| {
                let p = &self.battle.sides[side].roster[slot];
                PartyMonTruth {
                    roster_slot: slot,
                    species_id: self.dex.species.key(p.base_species).to_string(),
                    level: p.level,
                    hp: p.hp,
                    max_hp: p.maxhp,
                    status: if p.fainted || p.hp <= 0 {
                        "fnt".to_string()
                    } else {
                        p.status.as_str().to_string()
                    },
                    fainted: p.fainted || p.hp <= 0,
                }
            })
            .collect();
        let active_slot = active_id.map(|id| id.slot as usize).unwrap_or(party[0]);
        let truth = GroundTruthTurn {
            side,
            turn: self.battle.turn,
            now_token: now_token.clone(),
            phase: phase.action_name().to_ascii_lowercase(),
            active_slot,
            party: party_truth,
            legal_move_ids,
            has_legal_switch,
            is_auto_move,
            form_html: html.clone(),
            pdat_html: pdat_fresh,
            llog_html: llog_fresh,
        };

        let sc = &mut self.sides[side];
        sc.option_map = option_map;
        sc.expected_now = now_token;
        sc.expected_phase = phase;
        // Record truth only once per unique (turn, phase) decision point (avoid duplicates on retry).
        let is_dup = sc.truth_log.last().is_some_and(|last| {
            last.turn == truth.turn
                && last.phase == truth.phase
                && last.now_token == truth.now_token
                && last.active_slot == truth.active_slot
        });
        if !is_dup {
            sc.truth_log.push(truth);
        }
        html
    }

    fn render_finished_html(&self, outcome: Outcome) -> String {
        let banner = match outcome {
            Outcome::P1Win => format!(
                "<FONT SIZE=+3 COLOR=\"GoldenRod\">{} WIN!</FONT>",
                self.sides[0].name
            ),
            Outcome::P2Win => format!(
                "<FONT SIZE=+3 COLOR=\"GoldenRod\">{} WIN!</FONT>",
                self.sides[1].name
            ),
            Outcome::Tie => "<FONT SIZE=+3 COLOR=\"black\">DRAW!</FONT>".to_string(),
        };
        format!(
            "<html><head><title>PokemonBattleシミュレーター</title></head>\
            <body BgColor=\"snow\"><center>{banner}</center>\
            <p><a href=\"PS.cgi?ACTION=END\">終了</a></p></body></html>"
        )
    }

    fn try_advance_preview(&mut self) {
        if self.stage != RoomStage::PreviewCheck {
            return;
        }
        if !(self.sides[0].preview_confirmed && self.sides[1].preview_confirmed) {
            return;
        }
        let p0 = self.sides[0].preview_checked.unwrap();
        let p1 = self.sides[1].preview_checked.unwrap();
        let c0 = SearchChoice::Team([(p0[0] + 1) as u8, (p0[1] + 1) as u8, (p0[2] + 1) as u8]);
        let c1 = SearchChoice::Team([(p1[0] + 1) as u8, (p1[1] + 1) as u8, (p1[2] + 1) as u8]);
        let dex = Arc::clone(&self.dex);
        let ja = Arc::clone(&self.ja);
        if let Err(e) = self.battle.apply_choices(&dex, [Some(c0), Some(c1)]) {
            self.errors.push(format!("preview apply_choices error: {e:?}"));
            self.aborted = true;
            return;
        }
        self.llog.ingest_battle_log(&dex, &ja, &self.battle);
        self.stage = RoomStage::Battle;
        self.turn_epoch += 1;
    }

    fn try_advance_battle(&mut self) {
        if self.stage != RoomStage::Battle {
            return;
        }
        let needs = self.battle.needs_choice();
        for s in 0..2 {
            if needs[s] && self.sides[s].submitted_choice.is_none() {
                return;
            }
        }
        // Snapshot current PDAT and LLOG before advancing so chaos injectors can serve 1-turn-stale views!
        let p0_old = self.render_pdat_html(0);
        let p1_old = self.render_pdat_html(1);
        let llog_old = self.llog.render_llog_html(true);
        self.sides[0].prev_pdat_html = Some(p0_old);
        self.sides[1].prev_pdat_html = Some(p1_old);
        self.sides[0].prev_llog_html = Some(llog_old.clone());
        self.sides[1].prev_llog_html = Some(llog_old);

        let picks = [
            if needs[0] {
                self.sides[0].submitted_choice.take()
            } else {
                None
            },
            if needs[1] {
                self.sides[1].submitted_choice.take()
            } else {
                None
            },
        ];
        let dex = Arc::clone(&self.dex);
        let ja = Arc::clone(&self.ja);
        if let Err(e) = self.battle.apply_choices(&dex, picks) {
            self.errors.push(format!("battle apply_choices error: {e:?}"));
            self.aborted = true;
            return;
        }
        self.llog.ingest_battle_log(&dex, &ja, &self.battle);

        // Check outcome or L_TURN / safety cap.
        let safety_cap = if self.lturn > 0 { self.lturn } else { 80 };
        if let Some(o) = self.battle.outcome() {
            self.llog.set_outcome_banner(o);
            self.stage = RoomStage::Finished(o);
        } else if self.battle.turn > safety_cap {
            let o = judge_castle_turn_limit(&self.battle);
            self.llog.set_outcome_banner(o);
            self.stage = RoomStage::Finished(o);
        }
        self.turn_epoch += 1;
    }
}

struct SharedTwin {
    room: Mutex<TwinRoom>,
    cv: Condvar,
}

struct TwinTransport {
    side: usize,
    shared: Arc<SharedTwin>,
    records: Vec<RecordedWire>,
}

impl TwinTransport {
    fn new(side: usize, shared: Arc<SharedTwin>) -> Self {
        Self {
            side,
            shared,
            records: Vec::new(),
        }
    }

    fn record(&mut self, method: &str, url: &str, body: &str, wire: &HttpWire) {
        let seq = self.records.len();
        self.records.push(RecordedWire {
            seq,
            side: self.side,
            method: method.to_string(),
            url: url.to_string(),
            req_body: body.to_string(),
            status_code: wire.status_code,
            location: wire.location.clone(),
            html: wire.html.clone(),
        });
    }

    fn wire_ok(html: String) -> HttpWire {
        HttpWire {
            status_code: 200,
            location: String::new(),
            set_cookies: Vec::new(),
            html,
            had_encoding_errors: false,
        }
    }

    fn wire_redirect(location: &str) -> HttpWire {
        HttpWire {
            status_code: 302,
            location: location.to_string(),
            set_cookies: Vec::new(),
            html: String::new(),
            had_encoding_errors: false,
        }
    }

    fn wait_for_actionable(&self) -> Result<HttpWire, String> {
        let mut guard = self.shared.room.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if guard.aborted {
                return Err(format!("twin room aborted: {:?}", guard.errors));
            }
            match guard.stage {
                RoomStage::Empty => {
                    if self.side == 0 {
                        if guard.chaos.stale_title_before_entry
                            && !guard.sides[0].injected_stale_title
                        {
                            guard.sides[0].injected_stale_title = true;
                            return Ok(Self::wire_ok(
                                "<html><body><FONT COLOR=\"GoldenRod\">OldPlayer WIN!</FONT>\
                                <a href=\"PS.cgi?ACTION=END\">END</a></body></html>"
                                    .into(),
                            ));
                        }
                        let html = guard.render_entry_html(false);
                        return Ok(Self::wire_ok(html));
                    }
                    // P2 waits for P1 to enter before seeing occupied room.
                }
                RoomStage::P1Waiting => {
                    if self.side == 1 {
                        if !guard.sides[1].pdinput_done {
                            let html = guard.render_entry_html(true);
                            return Ok(Self::wire_ok(html));
                        }
                        // P2 already completed PDINPUT; wait until P1 finishes PDINPUT.
                    } else if !guard.sides[0].pdinput_done {
                        return Ok(Self::wire_redirect("/_/PDINPUT.cgi?sim=K"));
                    } else if guard.chaos.inject_waiting_pages && guard.rng.chance(1, 3) {
                        return Ok(Self::wire_ok(
                            "<html><head><meta http-equiv=\"refresh\" content=\"5\"></head>\
                            <body>エントリー待ち：対戦者を待っています</body></html>"
                                .into(),
                        ));
                    }
                }
                RoomStage::PreviewCheck => {
                    if !guard.sides[self.side].pdinput_done {
                        return Ok(Self::wire_redirect("/_/PDINPUT.cgi?sim=K"));
                    }
                    if guard.sides[self.side].preview_confirmed {
                        // Chaos: serve the exact post-SELECT waiting page from commit `ce13c08d`
                        // (`<meta http-equiv="refresh">` + `<input type="submit" value="更新">`)!
                        if guard.chaos.inject_waiting_pages
                            && !guard.sides[self.side].injected_waiting_select
                        {
                            guard.sides[self.side].injected_waiting_select = true;
                            return Ok(Self::wire_ok(
                                "<html><head><meta http-equiv=\"refresh\" content=\"5\"></head>\
                                <body>使用ポケモン選択\
                                <form Action=\"PS.cgi\"><input Type=\"submit\" Value=\"更新\"></form>\
                                </body></html>"
                                    .into(),
                            ));
                        }
                        // Otherwise block until opponent confirms preview.
                    } else if let Some(picked) = guard.sides[self.side].preview_checked {
                        let html = guard.render_select_html(self.side, picked);
                        return Ok(Self::wire_ok(html));
                    } else {
                        let html = guard.render_check_html(self.side);
                        return Ok(Self::wire_ok(html));
                    }
                }
                RoomStage::Battle => {
                    let needs = guard.battle.needs_choice();
                    if needs[self.side] && guard.sides[self.side].submitted_choice.is_none() {
                        if guard.chaos.inject_redirect_other && !guard.sides[self.side].injected_redirect {
                            guard.sides[self.side].injected_redirect = true;
                            return Ok(Self::wire_redirect("/PBS/_/K/PS.cgi"));
                        }
                        let html = guard.render_battle_turn_html(self.side);
                        return Ok(Self::wire_ok(html));
                    }
                    // Waiting for opponent: occasionally serve WaitingTurn under chaos.
                    if guard.chaos.inject_waiting_pages && guard.rng.chance(1, 10) {
                        return Ok(Self::wire_ok(
                            "<html><head><title>入力待ち</title></head>\
                            <body>相手の入力を待っています</body></html>"
                                .into(),
                        ));
                    }
                }
                RoomStage::Finished(outcome) => {
                    let html = guard.render_finished_html(outcome);
                    return Ok(Self::wire_ok(html));
                }
            }

            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                let st = guard.stage;
                guard.aborted = true;
                guard.errors.push(format!(
                    "side {} timed out waiting in stage {st:?}",
                    self.side
                ));
                self.shared.cv.notify_all();
                return Err("twin room wait timeout".into());
            }
            let (next_guard, _) = self
                .shared
                .cv
                .wait_timeout(guard, rem.min(Duration::from_millis(50)))
                .unwrap();
            guard = next_guard;
        }
    }
}

fn parse_form_body(body: &str) -> HashMap<String, String> {
    url::form_urlencoded::parse(body.as_bytes())
        .map(|(k, v)| (k.into_owned().to_ascii_uppercase(), v.into_owned()))
        .collect()
}

impl CastleTransport for TwinTransport {
    fn set_cookie(&mut self, _url_str: &str, name: &str, value: &str) -> Result<(), String> {
        if name == "PD0" && !value.is_empty() {
            let mut g = self.shared.room.lock().unwrap();
            g.sides[self.side].pd0_set = true;
        }
        Ok(())
    }

    fn get(&mut self, url_str: &str) -> Result<HttpWire, String> {
        let wire = if url_str.contains("ACTION=TITLE") {
            let mut g = self.shared.room.lock().unwrap();
            let occ = g.stage != RoomStage::Empty;
            let html = g.render_entry_html(occ);
            Self::wire_ok(html)
        } else if url_str.contains("ACTION=PDAT") {
            let mut g = self.shared.room.lock().unwrap();
            if g.chaos.inject_empty_pdat && g.rng.chance(1, 6) {
                Self::wire_ok("<html><body>empty pdat</body></html>".into())
            } else if g.chaos.inject_stale_pdat
                && g.sides[self.side].prev_pdat_html.is_some()
                && g.rng.chance(1, 4)
            {
                let stale = g.sides[self.side].prev_pdat_html.clone().unwrap();
                Self::wire_ok(stale)
            } else {
                Self::wire_ok(g.render_pdat_html(self.side))
            }
        } else if url_str.contains("ACTION=LLOG") {
            let mut g = self.shared.room.lock().unwrap();
            if g.chaos.inject_llog_transient_fail && g.sides[self.side].llog_fail_budget > 0 {
                g.sides[self.side].llog_fail_budget -= 1;
                Self::wire_ok("<html><h1>ERROR!</h1>busy</html>".into())
            } else if g.chaos.inject_stale_llog
                && g.sides[self.side].stale_llog_budget > 0
                && g.sides[self.side].prev_llog_html.is_some()
            {
                g.sides[self.side].stale_llog_budget -= 1;
                let stale = g.sides[self.side].prev_llog_html.clone().unwrap();
                Self::wire_ok(stale)
            } else {
                // Reload transient failure/stale budgets occasionally (at most 1 retry consumed per turn).
                if g.chaos.inject_llog_transient_fail && g.rng.chance(1, 8) {
                    g.sides[self.side].llog_fail_budget = 1;
                } else if g.chaos.inject_stale_llog && g.rng.chance(1, 5) {
                    g.sides[self.side].stale_llog_budget = 1;
                }
                let live_footer = !matches!(g.stage, RoomStage::Finished(_));
                Self::wire_ok(g.llog.render_llog_html(live_footer))
            }
        } else {
            self.wait_for_actionable()?
        };
        self.record("GET", url_str, "", &wire);
        Ok(wire)
    }

    fn post_raw(
        &mut self,
        url_str: &str,
        body: &str,
        _max_attempts: u32,
    ) -> Result<HttpWire, String> {
        let fields = parse_form_body(body);
        let wire = if url_str.contains("PDINPUT.cgi") {
            let mut g = self.shared.room.lock().unwrap();
            if !g.sides[self.side].pd0_set {
                return Err("PDINPUT POST without PD0 cookie".into());
            }
            if fields.get("CBAN").map(String::as_str) != Some("1") {
                return Err(format!("PDINPUT POST missing CBAN=1: {body}"));
            }
            g.sides[self.side].pdinput_done = true;
            if g.sides[0].pdinput_done && g.sides[1].pdinput_done && g.stage == RoomStage::P1Waiting
            {
                g.stage = RoomStage::PreviewCheck;
            }
            self.shared.cv.notify_all();
            Self::wire_redirect("/PBS/_/K/PS.cgi")
        } else {
            let action = fields.get("ACTION").cloned().unwrap_or_default();
            match action.as_str() {
                "ENTORY" => {
                    let mut g = self.shared.room.lock().unwrap();
                    g.sides[self.side].pass = fields.get("PASS").cloned().unwrap_or_default();
                    if self.side == 0 && g.stage == RoomStage::Empty {
                        g.stage = RoomStage::P1Waiting;
                    }
                    self.shared.cv.notify_all();
                    Self::wire_redirect("/_/PDINPUT.cgi?sim=K")
                }
                "CHECK" => {
                    let mut g = self.shared.room.lock().unwrap();
                    let sente = fields
                        .get("SENTE")
                        .and_then(|v| v.parse::<usize>().ok())
                        .and_then(|k| k.checked_sub(1))
                        .ok_or_else(|| format!("invalid CHECK SENTE in {body}"))?;
                    let mut bench = Vec::new();
                    for k in 1..=6usize {
                        if fields.get(&format!("P{k}")).map(String::as_str) == Some("1") {
                            let idx = k - 1;
                            if idx != sente {
                                bench.push(idx);
                            }
                        }
                    }
                    if bench.len() != 2 {
                        return Err(format!("CHECK must select 2 bench checkboxes: {body}"));
                    }
                    let picked = [sente, bench[0], bench[1]];
                    g.sides[self.side].preview_checked = Some(picked);
                    let html = g.render_select_html(self.side, picked);
                    Self::wire_ok(html)
                }
                "SELECT" => {
                    let mut g = self.shared.room.lock().unwrap();
                    if g.chaos.inject_select_reject && !g.sides[self.side].injected_select_reject {
                        g.sides[self.side].injected_select_reject = true;
                        let picked = g.sides[self.side].preview_checked.unwrap();
                        let html = g.render_select_html(self.side, picked);
                        drop(g);
                        // Return unconsumed PreviewSelect form once to exercise retry logic!
                        let w = Self::wire_ok(html);
                        self.record("POST", url_str, body, &w);
                        return Ok(w);
                    }
                    g.sides[self.side].preview_confirmed = true;
                    g.try_advance_preview();
                    self.shared.cv.notify_all();
                    drop(g);
                    self.wait_for_actionable()?
                }
                "INPUT" | "CHANGE" | "BATONN" => {
                    let mut g = self.shared.room.lock().unwrap();
                    let mv = fields.get("MOVE").cloned().unwrap_or_default();
                    let now = fields.get("NOW").cloned().unwrap_or_default();
                    if action != g.sides[self.side].expected_phase.action_name()
                        || now != g.sides[self.side].expected_now
                    {
                        return Err(format!(
                            "stale/wrong POST action={action} now={now} expected={} now={}",
                            g.sides[self.side].expected_phase.action_name(),
                            g.sides[self.side].expected_now
                        ));
                    }
                    if g.chaos.inject_battle_post_reject
                        && g.sides[self.side].injected_battle_reject_count < 1
                        && g.rng.chance(1, 5)
                    {
                        g.sides[self.side].injected_battle_reject_count += 1;
                        drop(g);
                        let w = Self::wire_ok(
                            "<html><h1>ERROR!</h1>transient post reject</html>".into(),
                        );
                        self.record("POST", url_str, body, &w);
                        return Ok(w);
                    }
                    let choice = g.sides[self.side]
                        .option_map
                        .get(&mv)
                        .copied()
                        .ok_or_else(|| {
                            format!(
                                "illegal MOVE `{mv}` not in rendered option_map {:?}",
                                g.sides[self.side].option_map.keys().collect::<Vec<_>>()
                            )
                        })?;
                    g.sides[self.side].submitted_choice = Some(choice);
                    g.try_advance_battle();
                    self.shared.cv.notify_all();
                    drop(g);
                    self.wait_for_actionable()?
                }
                "TAIJOU" => {
                    let mut g = self.shared.room.lock().unwrap();
                    g.aborted = true;
                    self.shared.cv.notify_all();
                    Self::wire_ok("<html><body>退室しました</body></html>".into())
                }
                other => return Err(format!("unexpected POST ACTION={other}")),
            }
        };
        self.record("POST", url_str, body, &wire);
        Ok(wire)
    }
}

// ---------------------------------------------------------------------------
// Stress Scenario Decks (including rare Gen 2 mechanics + edge-case names)
// ---------------------------------------------------------------------------

const CHAOS_DECKS: &[(&str, &str)] = &[
    (
        "baton-perish-sub",
        "Jolteon (M) @ Mint Berry\nLevel: 50\n- Thunderbolt\n- Agility\n- Substitute\n- Baton Pass\n\n\
         Gengar (M) @ Miracle Berry\nLevel: 50\n- Mean Look\n- Perish Song\n- Destiny Bond\n- Thunderbolt\n\n\
         Snorlax (M) @ Leftovers\nLevel: 55\n- Body Slam\n- Curse\n- Rest\n- Sleep Talk\n\n\
         Umbreon (M) @ Gold Berry\nLevel: 50\n- Mean Look\n- Baton Pass\n- Charm\n- Rest\n\n\
         Skarmory (M) @ Quick Claw\nLevel: 50\n- Drill Peck\n- Whirlwind\n- Curse\n- Rest\n\n\
         Forretress (M) @ Focus Band\nLevel: 50\n- Spikes\n- Rapid Spin\n- Explosion\n- Hidden Power Bug\n",
    ),
    (
        "weather-status-lock",
        "Tyranitar (M) @ Leftovers\nLevel: 55\n- Rock Slide\n- Crunch\n- Pursuit\n- DynamicPunch\n\n\
         Dragonite (M) @ Miracle Berry\nLevel: 55\n- Outrage\n- Hyper Beam\n- Fly\n- Thunder Wave\n\n\
         Blissey (F) @ Mint Berry\nLevel: 50\n- Heal Bell\n- Softboiled\n- Ice Beam\n- Sing\n\n\
         Nidoran-M (M) @ PRZCureBerry\nLevel: 50\n- Toxic\n- Double-Edge\n- Disable\n- Protect\n\n\
         Nidoran-F (F) @ PSNCureBerry\nLevel: 50\n- Bite\n- Toxic\n- Substitute\n- Protect\n\n\
         Exeggutor (M) @ Gold Berry\nLevel: 50\n- Sleep Powder\n- Leech Seed\n- Psychic\n- Explosion\n",
    ),
    (
        "transform-encore-traps",
        "Ditto @ Metal Powder\nLevel: 50\n- Transform\n\n\
         Clefable (F) @ Gold Berry\nLevel: 50\n- Encore\n- Metronome\n- Moonlight\n- Belly Drum\n\n\
         Misdreavus (F) @ Focus Band\nLevel: 50\n- Pain Split\n- Perish Song\n- Mean Look\n- Protect\n\n\
         Porygon2 @ Miracle Berry\nLevel: 50\n- Conversion 2\n- Recover\n- Ice Beam\n- Thunderbolt\n\n\
         Miltank (F) @ Leftovers\nLevel: 55\n- Body Slam\n- Milk Drink\n- Heal Bell\n- Growl\n\n\
         Alakazam (M) @ Mint Berry\nLevel: 50\n- Psychic\n- Encore\n- Disable\n- Recover\n",
    ),
    (
        "screens-safeguard-boom",
        "Raikou @ Mint Berry\nLevel: 55\n- Thunderbolt\n- Reflect\n- Roar\n- Rest\n\n\
         Starmie @ Leftovers\nLevel: 50\n- Surf\n- Rapid Spin\n- Light Screen\n- Recover\n\n\
         Meganium (M) @ Gold Berry\nLevel: 50\n- Razor Leaf\n- Safeguard\n- Synthesis\n- Light Screen\n\n\
         Cloyster (M) @ Miracle Berry\nLevel: 50\n- Spikes\n- Surf\n- Toxic\n- Explosion\n\n\
         Steelix (M) @ Quick Claw\nLevel: 50\n- Earthquake\n- Roar\n- Curse\n- Explosion\n\n\
         Machamp (M) @ Focus Band\nLevel: 50\n- Cross Chop\n- Rock Slide\n- Curse\n- Rest\n",
    ),
];

const EDGE_NAMES: &[(&str, &str)] = &[
    ("twinP1", "twinP2"),
    ("A−1", "DRAW"),
    ("しのぶ", "オレの心"),
    ("twinはの1", "twin_WIN"),
    ("0-4中", "ここか、祭りの場所は"),
];

fn write_team_txt(path: &Path, sets: &[PokemonSet]) -> Result<(), String> {
    let mut out = String::new();
    for s in sets {
        if s.item.is_empty() {
            out.push_str(&format!("{}\n", s.species));
        } else {
            out.push_str(&format!("{} @ {}\n", s.species, s.item));
        }
        out.push_str(&format!("Level: {}\n", s.level));
        if let Some(g) = &s.gender {
            if !g.is_empty() {
                out.push_str(&format!("Gender: {g}\n"));
            }
        }
        for mv in &s.moves {
            out.push_str(&format!("- {mv}\n"));
        }
        out.push('\n');
    }
    fs::write(path, out).map_err(|e| e.to_string())
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

// ---------------------------------------------------------------------------
// Ground-Truth Engine Oracle & Mid-Game Reconnect Verifier
// ---------------------------------------------------------------------------

fn verify_side_against_engine(
    dex: &Dex,
    side: usize,
    trainer_name: &str,
    own_sets: &[PokemonSet],
    side_dir: &Path,
    truths: &[GroundTruthTurn],
    records: &[RecordedWire],
    verify_reconnect: bool,
) -> Vec<String> {
    let mut errs = Vec::new();
    let castle_dir = side_dir.join("castle");
    let anomalies = read_jsonl(&castle_dir.join("anomalies.jsonl"));
    // Under chaos, intentional transient server errors / select rejects / post rejects are expected.
    for a in &anomalies {
        let kind = a["kind"].as_str().unwrap_or("");
        let allowed_chaos = matches!(
            kind,
            "SELECT_UNCONSUMED" | "POST_REJECTED" | "SERVER_ERROR"
        );
        if !allowed_chaos {
            errs.push(format!("side {side} anomaly {kind}: {}", a["detail"]));
        }
    }

    let mut decisions = Vec::new();
    if let Ok(rd) = fs::read_dir(castle_dir.join("decisions")) {
        let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            decisions.extend(read_jsonl(&p));
        }
    }

    let battle_decs: Vec<&Value> = decisions
        .iter()
        .filter(|d| d["phase"].as_str().is_some_and(|p| p != "preview"))
        .collect();

    for d in &decisions {
        if !d["fallback"].is_null() {
            errs.push(format!(
                "side {side} phase={} turn={} fallback={}",
                d["phase"], d["turn"], d["fallback"]
            ));
        }
        if let Some(u) = d["unrecognized_llog_lines"].as_array() {
            if !u.is_empty() {
                errs.push(format!(
                    "side {side} turn={} unrecognized_llog_lines={u:?}",
                    d["turn"]
                ));
            }
        }
    }

    if battle_decs.len() != truths.len() {
        errs.push(format!(
            "side {side} battle decisions count {} != engine truth turns {}",
            battle_decs.len(),
            truths.len()
        ));
    }

    for (idx, (dec, truth)) in battle_decs.iter().zip(truths.iter()).enumerate() {
        let Some(req_str) = dec["request"].as_str() else {
            if dec["resolution"].as_str() == Some("sole-legal-option") {
                continue;
            }
            errs.push(format!("side {side} decision #{idx} missing request_json"));
            continue;
        };
        let Ok(req) = serde_json::from_str::<Value>(req_str) else {
            errs.push(format!("side {side} decision #{idx} invalid request JSON"));
            continue;
        };
        let Some(party_arr) = req["side"]["pokemon"].as_array() else {
            errs.push(format!("side {side} decision #{idx} missing side.pokemon"));
            continue;
        };
        if party_arr.len() != truth.party.len() {
            errs.push(format!(
                "side {side} T{} party len {} != truth {}",
                truth.turn,
                party_arr.len(),
                truth.party.len()
            ));
            continue;
        }
        // Verify forceSwitch parity
        let is_fs = truth.phase == "change" || truth.phase == "batonn";
        let req_fs = req["forceSwitch"].as_array().is_some();
        if is_fs != req_fs {
            errs.push(format!(
                "side {side} T{} phase={} forceSwitch mismatch (req_fs={req_fs})",
                truth.turn, truth.phase
            ));
        }

        // Verify ALL 3 party mons (active + bench) HP, fainted, and status parity!
        for pmon_val in party_arr {
            let ident = pmon_val["ident"].as_str().unwrap_or("");
            let sp_name = ident.split(": ").nth(1).unwrap_or("");
            let sp_id = toid(sp_name);
            let cond = pmon_val["condition"].as_str().unwrap_or("");
            if let Some(m_truth) = truth.party.iter().find(|m| m.species_id == sp_id) {
                if m_truth.fainted {
                    if cond != "0 fnt" {
                        errs.push(format!(
                            "side {side} T{} ({}) fainted {sp_id} condition `{cond}` != `0 fnt`",
                            truth.turn, truth.phase
                        ));
                    }
                } else {
                    let want_hp = format!("{}/{}", m_truth.hp, m_truth.max_hp);
                    if !cond.starts_with(&want_hp) {
                        errs.push(format!(
                            "side {side} T{} ({}) {sp_id} HP `{cond}` != truth `{want_hp}`",
                            truth.turn, truth.phase
                        ));
                    }
                    let req_st = cond.split_whitespace().nth(1).unwrap_or("");
                    // Note: Castle PDAT/top table displays `tox` as `毒` (`psn`); allow `psn` when
                    // bench/tox wasn't distinguished on reconnect, otherwise require exact match.
                    let status_ok = req_st == m_truth.status
                        || (m_truth.status == "tox" && req_st == "psn");
                    if !status_ok {
                        errs.push(format!(
                            "side {side} T{} ({}) {sp_id} status `{req_st}` != truth `{}`",
                            truth.turn, truth.phase, m_truth.status
                        ));
                    }
                }
            }
        }

        // Verify trapped flag agrees with engine `has_legal_switch` on INPUT turns.
        if truth.phase == "input" {
            let req_trapped = req["active"][0]["trapped"].as_bool().unwrap_or(false);
            if req_trapped == truth.has_legal_switch {
                errs.push(format!(
                    "side {side} T{} trapped={req_trapped} contradicts has_legal_switch={}",
                    truth.turn, truth.has_legal_switch
                ));
            }
        }
    }

    // Verify mid-game reconnect on a sampled mid-game turn (zero prior preview state!).
    if verify_reconnect {
        if let Some(mid) = truths.get(truths.len() / 2) {
            let room_url = RoomUrl::parse(ROOM_URL_STR).unwrap();
            let wire = HttpWire {
                status_code: 200,
                location: String::new(),
                set_cookies: Vec::new(),
                html: mid.form_html.clone(),
                had_encoding_errors: false,
            };
            if let PageState::BattleTurn(form) = decode_page(&wire, &room_url, Vocab::shared()) {
                let pdat = decode_pdat(&mid.pdat_html, Vocab::shared()).ok();
                let cfg = SessionConfig {
                    ruleset: Ruleset::castle_free(),
                    search_c: 0.4,
                    adaptive_battle: false,
                    battle_iters: 1,
                    preview_iters: 1,
                    random_driver: false,
                    probe_driver: true,
                    seed_pinned: true,
                    base_seed: 99,
                    belief_prior: None,
                    pick_prior: None,
                };
                let mut fresh = CastleSession::new(
                    trainer_name.to_string(),
                    own_sets.to_vec(),
                    cfg,
                    base_meta_pool(),
                    1,
                );
                match fresh.decide_turn(dex, &form, pdat.as_ref(), Some(&mid.llog_html)) {
                    Ok(dec) => {
                        if let Some(fb) = dec.fallback {
                            errs.push(format!(
                                "side {side} mid-game reconnect T{} fallback={fb}",
                                mid.turn
                            ));
                        }
                    }
                    Err(e) => {
                        errs.push(format!(
                            "side {side} mid-game reconnect T{} err={e}",
                            mid.turn
                        ));
                    }
                }
            }
        }
    }

    // Verify final saved LLOG decodes cleanly with zero unknown lines.
    if let Ok(rd) = fs::read_dir(castle_dir.join("llog")) {
        for entry in rd.flatten() {
            if let Ok(html) = fs::read_to_string(entry.path()) {
                match decode_preview(&html, Vocab::shared())
                    .and_then(|p| decode_llog(&html, Some(&p), &LlogOptions::default(), Vocab::shared()))
                {
                    Ok(ll) => {
                        if !ll.unknown_lines.is_empty() {
                            errs.push(format!(
                                "side {side} final LLOG unknown_lines={:?}",
                                ll.unknown_lines
                            ));
                        }
                    }
                    Err(e) => errs.push(format!("side {side} final LLOG decode err: {e}")),
                }
            }
        }
    }

    // Check no recorded page unexpectedly decoded as Unknown.
    let room_url = RoomUrl::parse(ROOM_URL_STR).unwrap();
    for r in records {
        if r.url.contains("ACTION=PDAT") || r.url.contains("ACTION=LLOG") || r.url.contains("PDINPUT") {
            continue;
        }
        let w = HttpWire {
            status_code: r.status_code,
            location: r.location.clone(),
            set_cookies: Vec::new(),
            html: r.html.clone(),
            had_encoding_errors: false,
        };
        if matches!(decode_page(&w, &room_url, Vocab::shared()), PageState::Unknown) {
            errs.push(format!(
                "side {side} seq={} decoded PageState::Unknown fp={}",
                r.seq,
                structural_fingerprint(&w, &room_url, Vocab::shared())
            ));
        }
    }

    errs
}

// ---------------------------------------------------------------------------
// Single Twin Game Runner + Repro Dumper
// ---------------------------------------------------------------------------

struct GameResultReport {
    ok: bool,
    turns: u16,
    decisions: usize,
    errors: Vec<String>,
    fingerprints: BTreeSet<String>,
    repro_path: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn run_one_twin_game(
    dex: &Arc<Dex>,
    learnsets: &Learnsets,
    ja: &Arc<JaRenderVocab>,
    meta_pool_teams: &[Vec<PokemonSet>],
    chaos_pool_teams: &[Vec<PokemonSet>],
    game_idx: usize,
    seed: u64,
    lturn: u16,
    deck_mode: &str,
    search_iters: Option<u32>,
    chaos: ChaosConfig,
    work_root: &Path,
    repro_dir: Option<&Path>,
) -> GameResultReport {
    let mut rng = Rng::new(seed ^ (game_idx as u64).wrapping_mul(0x9e37_79b9));
    let pick_team_sets = |r: &mut Rng| -> Vec<PokemonSet> {
        match deck_mode {
            "meta" => meta_pool_teams[r.below(meta_pool_teams.len())].clone(),
            "chaos" => chaos_pool_teams[r.below(chaos_pool_teams.len())].clone(),
            _ => {
                if r.chance(1, 2) {
                    chaos_pool_teams[r.below(chaos_pool_teams.len())].clone()
                } else {
                    meta_pool_teams[r.below(meta_pool_teams.len())].clone()
                }
            }
        }
    };
    let ruleset = if lturn == 0 {
        Ruleset::castle_free()
    } else {
        Ruleset::CastlePbs(CastleOverlayConfig {
            turn_limit: Some(lturn),
            ..CastleOverlayConfig::free()
        })
    };
    let p1_sets = canonicalize_sets(&pick_team_sets(&mut rng), dex, learnsets, ruleset)
        .expect("canonicalize p1");
    let p2_sets = canonicalize_sets(&pick_team_sets(&mut rng), dex, learnsets, ruleset)
        .expect("canonicalize p2");
    let (p1_name, p2_name) = if chaos.enabled {
        EDGE_NAMES[rng.below(EDGE_NAMES.len())]
    } else {
        ("twinP1", "twinP2")
    };

    let game_dir = work_root.join(format!("g_{game_idx:05}"));
    let _ = fs::remove_dir_all(&game_dir);
    let p1_dir = game_dir.join("p1");
    let p2_dir = game_dir.join("p2");
    fs::create_dir_all(&p1_dir).unwrap();
    fs::create_dir_all(&p2_dir).unwrap();
    let p1_team_path = game_dir.join("p1.txt");
    let p2_team_path = game_dir.join("p2.txt");
    write_team_txt(&p1_team_path, &p1_sets).unwrap();
    write_team_txt(&p2_team_path, &p2_sets).unwrap();

    let room = match TwinRoom::new(
        Arc::clone(dex),
        Arc::clone(ja),
        p1_name.to_string(),
        p2_name.to_string(),
        &p1_sets,
        &p2_sets,
        lturn,
        seed.wrapping_add(game_idx as u64 * 17),
        chaos.clone(),
    ) {
        Ok(r) => r,
        Err(e) => {
            return GameResultReport {
                ok: false,
                turns: 0,
                decisions: 0,
                errors: vec![e],
                fingerprints: BTreeSet::new(),
                repro_path: None,
            };
        }
    };

    let shared = Arc::new(SharedTwin {
        room: Mutex::new(room),
        cv: Condvar::new(),
    });
    let stop = Arc::new(AtomicBool::new(false));

    let make_args = |name: &str, mode: &str, team_p: &Path, log_p: &Path, sd: u64, lt: u16| CastleArgs {
        room: ROOM_URL_STR.to_string(),
        name: name.to_string(),
        pass: "twinpass".to_string(),
        msg: "twin".to_string(),
        mode: mode.to_string(),
        team: team_p.display().to_string(),
        seed: Some(sd),
        poll_ms: 0,
        host_timeout_sec: 30,
        games: 1,
        lturn: lt,
        no_human_delay: true,
        random: false,
        probe_driver: search_iters.is_none(),
        iters: search_iters,
        preview_iters: search_iters,
        log_dir: Some(log_p.display().to_string()),
        quiet: true,
        ..CastleArgs::default()
    };

    let a1 = make_args(p1_name, "host", &p1_team_path, &p1_dir, seed ^ 1, lturn);
    let a2 = make_args(p2_name, "join", &p2_team_path, &p2_dir, seed ^ 2, 0);

    let sh1 = Arc::clone(&shared);
    let st1 = Arc::clone(&stop);
    let h1 = thread::spawn(move || {
        let mut tr = TwinTransport::new(0, sh1);
        let res = run_with_transport(a1, &mut tr, || st1.load(Ordering::Relaxed), |_, _, _| {});
        (res, tr.records)
    });

    let sh2 = Arc::clone(&shared);
    let st2 = Arc::clone(&stop);
    let h2 = thread::spawn(move || {
        let mut tr = TwinTransport::new(1, sh2);
        let res = run_with_transport(a2, &mut tr, || st2.load(Ordering::Relaxed), |_, _, _| {});
        (res, tr.records)
    });

    let (r1, rec1) = h1
        .join()
        .unwrap_or_else(|_| (Err("p1 panicked".into()), Vec::new()));
    let (r2, rec2) = h2
        .join()
        .unwrap_or_else(|_| (Err("p2 panicked".into()), Vec::new()));

    let mut errors = Vec::new();
    if let Err(e) = r1 {
        errors.push(format!("p1 runner error: {e}"));
    }
    if let Err(e) = r2 {
        errors.push(format!("p2 runner error: {e}"));
    }

    let (turns, stage, room_errs, t0, t1) = {
        let g = shared.room.lock().unwrap();
        (
            g.battle.turn,
            g.stage,
            g.errors.clone(),
            g.sides[0].truth_log.clone(),
            g.sides[1].truth_log.clone(),
        )
    };
    errors.extend(room_errs);

    // Check outcome parity against true engine outcome.
    let m1 = read_jsonl(&p1_dir.join("castle/matches.jsonl"));
    let m2 = read_jsonl(&p2_dir.join("castle/matches.jsonl"));
    let o1 = m1.first().and_then(|v| v["outcome"].as_str()).unwrap_or("NONE");
    let o2 = m2.first().and_then(|v| v["outcome"].as_str()).unwrap_or("NONE");
    match stage {
        RoomStage::Finished(Outcome::P1Win) => {
            if (o1, o2) != ("WIN", "LOSE") {
                errors.push(format!("outcome mismatch vs engine P1Win: p1={o1} p2={o2}"));
            }
        }
        RoomStage::Finished(Outcome::P2Win) => {
            if (o1, o2) != ("LOSE", "WIN") {
                errors.push(format!("outcome mismatch vs engine P2Win: p1={o1} p2={o2}"));
            }
        }
        RoomStage::Finished(Outcome::Tie) => {
            if (o1, o2) != ("DRAW", "DRAW") {
                errors.push(format!("outcome mismatch vs engine Tie: p1={o1} p2={o2}"));
            }
        }
        other => errors.push(format!("room did not finish cleanly: {other:?}")),
    }

    errors.extend(verify_side_against_engine(
        dex,
        0,
        p1_name,
        &p1_sets,
        &p1_dir,
        &t0,
        &rec1,
        chaos.verify_reconnect,
    ));
    errors.extend(verify_side_against_engine(
        dex,
        1,
        p2_name,
        &p2_sets,
        &p2_dir,
        &t1,
        &rec2,
        chaos.verify_reconnect,
    ));

    let room_url = RoomUrl::parse(ROOM_URL_STR).unwrap();
    let mut fingerprints = BTreeSet::new();
    for r in rec1.iter().chain(rec2.iter()) {
        if !r.url.contains("ACTION=PDAT") && !r.url.contains("ACTION=LLOG") {
            let w = HttpWire {
                status_code: r.status_code,
                location: r.location.clone(),
                set_cookies: Vec::new(),
                html: r.html.clone(),
                had_encoding_errors: false,
            };
            fingerprints.insert(structural_fingerprint(&w, &room_url, Vocab::shared()));
        }
    }

    let ok = errors.is_empty();
    let mut repro_path = None;
    if !ok {
        if let Some(rdir) = repro_dir {
            let _ = fs::create_dir_all(rdir);
            let sig = sha256_hex(errors.join("\n").as_bytes());
            let file = rdir.join(format!("repro_twin_{}.json", &sig[..12]));
            let bundle = json!({
                "schema": "castle-repro-v1",
                "source": "castle_twin_fuzz",
                "ts": utc_now_iso(),
                "signature": &sig[..16],
                "game_idx": game_idx,
                "seed": seed,
                "lturn": lturn,
                "deck_mode": deck_mode,
                "chaos": chaos,
                "p1_name": p1_name,
                "p2_name": p2_name,
                "p1_sets": p1_sets,
                "p2_sets": p2_sets,
                "errors": errors,
                "p1_truth_tail": t0.last(),
                "p2_truth_tail": t1.last(),
                "p1_transcript": rec1,
                "p2_transcript": rec2,
            });
            let _ = fs::write(&file, serde_json::to_string_pretty(&bundle).unwrap_or_default());
            repro_path = Some(file.display().to_string());
        }
    }
    let _ = fs::remove_dir_all(&game_dir);

    GameResultReport {
        ok,
        turns,
        decisions: t0.len() + t1.len(),
        errors,
        fingerprints,
        repro_path,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut games: usize = 40;
    let mut seed: u64 = 1;
    let mut threads: usize = 4;
    let mut lturn: u16 = 40;
    let mut deck_mode = "mixed".to_string();
    let mut search_iters: Option<u32> = None;
    let mut chaos_on = false;
    let mut repro_dir = PathBuf::from("/tmp/castle-twin-repros");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--games" if i + 1 < args.len() => {
                games = args[i + 1].parse().expect("valid --games");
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
            "--lturn" if i + 1 < args.len() => {
                lturn = args[i + 1].parse().expect("valid --lturn");
                i += 2;
            }
            "--deck-mode" if i + 1 < args.len() => {
                deck_mode = args[i + 1].clone();
                i += 2;
            }
            "--search-iters" if i + 1 < args.len() => {
                let n: u32 = args[i + 1].parse().expect("valid --search-iters");
                search_iters = (n > 0).then_some(n);
                i += 2;
            }
            "--chaos" => {
                chaos_on = true;
                i += 1;
            }
            "--repro-dir" if i + 1 < args.len() => {
                repro_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }

    let t0 = Instant::now();
    let dex = Arc::new(load_dex());
    let learnsets = Arc::new(load_learnsets());
    let ja = Arc::new(JaRenderVocab::load());

    let pool = embedded_v5_pool();
    let meta_pool_teams: Arc<Vec<Vec<PokemonSet>>> =
        Arc::new(pool.teams.into_iter().map(|t| t.sets).collect());
    let chaos_pool_teams: Arc<Vec<Vec<PokemonSet>>> = Arc::new(
        CHAOS_DECKS
            .iter()
            .map(|(name, txt)| {
                let sets = import_showdown_txt(txt, &dex)
                    .unwrap_or_else(|e| panic!("chaos deck `{name}` parse error: {e}"));
                canonicalize_sets(&sets, &dex, &learnsets, Ruleset::castle_free())
                    .unwrap_or_else(|e| panic!("chaos deck `{name}` validation error: {e}"))
            })
            .collect(),
    );

    let work_root = std::env::temp_dir().join(format!(
        "nc2000-twin-work-{}-{}",
        std::process::id(),
        seed
    ));
    let _ = fs::remove_dir_all(&work_root);
    fs::create_dir_all(&work_root).unwrap();

    let next_idx = Arc::new(AtomicUsize::new(0));
    let total_passed = Arc::new(AtomicUsize::new(0));
    let total_failed = Arc::new(AtomicUsize::new(0));
    let total_turns = Arc::new(AtomicUsize::new(0));
    let total_decisions = Arc::new(AtomicUsize::new(0));
    let all_fps: Arc<Mutex<BTreeSet<String>>> = Arc::new(Mutex::new(BTreeSet::new()));
    let sample_errors: Arc<Mutex<BTreeMap<String, usize>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let sample_repros: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let mut handles = Vec::new();
    for _ in 0..threads.min(games.max(1)) {
        let dex = Arc::clone(&dex);
        let learnsets = Arc::clone(&learnsets);
        let ja = Arc::clone(&ja);
        let meta = Arc::clone(&meta_pool_teams);
        let ch_decks = Arc::clone(&chaos_pool_teams);
        let next_idx = Arc::clone(&next_idx);
        let total_passed = Arc::clone(&total_passed);
        let total_failed = Arc::clone(&total_failed);
        let total_turns = Arc::clone(&total_turns);
        let total_decisions = Arc::clone(&total_decisions);
        let all_fps = Arc::clone(&all_fps);
        let sample_errors = Arc::clone(&sample_errors);
        let sample_repros = Arc::clone(&sample_repros);
        let work_root = work_root.clone();
        let repro_dir = repro_dir.clone();
        let deck_mode = deck_mode.clone();

        handles.push(thread::spawn(move || loop {
            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= games {
                break;
            }
            let chaos = if chaos_on {
                ChaosConfig::full()
            } else {
                ChaosConfig::none()
            };
            let rep = run_one_twin_game(
                &dex,
                &learnsets,
                &ja,
                &meta,
                &ch_decks,
                idx,
                seed,
                lturn,
                &deck_mode,
                search_iters,
                chaos,
                &work_root,
                Some(&repro_dir),
            );
            total_turns.fetch_add(rep.turns as usize, Ordering::Relaxed);
            total_decisions.fetch_add(rep.decisions, Ordering::Relaxed);
            {
                let mut fps = all_fps.lock().unwrap();
                fps.extend(rep.fingerprints);
            }
            if rep.ok {
                total_passed.fetch_add(1, Ordering::Relaxed);
            } else {
                total_failed.fetch_add(1, Ordering::Relaxed);
                let mut errs = sample_errors.lock().unwrap();
                for e in rep.errors {
                    *errs.entry(e).or_insert(0) += 1;
                }
                if let Some(rp) = rep.repro_path {
                    let mut rps = sample_repros.lock().unwrap();
                    if rps.len() < 10 {
                        rps.push(rp);
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }
    let _ = fs::remove_dir_all(&work_root);

    let failed = total_failed.load(Ordering::Relaxed);
    let passed = total_passed.load(Ordering::Relaxed);
    let turns = total_turns.load(Ordering::Relaxed);
    let decisions = total_decisions.load(Ordering::Relaxed);
    let fps_count = all_fps.lock().unwrap().len();
    let errs_map = sample_errors.lock().unwrap().clone();
    let repros = sample_repros.lock().unwrap().clone();
    let elapsed_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;

    let top_errors: Vec<Value> = errs_map
        .iter()
        .take(15)
        .map(|(k, v)| json!({"error": k, "count": v}))
        .collect();

    let summary = json!({
        "ok": failed == 0,
        "games": games,
        "passed": passed,
        "failed": failed,
        "turns": turns,
        "decisions": decisions,
        "chaos": chaos_on,
        "deck_mode": deck_mode,
        "unique_page_fingerprints": fps_count,
        "elapsed_s": elapsed_s,
        "repro_dir": repro_dir.display().to_string(),
        "sample_repros": repros,
        "top_errors": top_errors,
    });
    println!("{summary}");
    if failed > 0 {
        std::process::exit(1);
    }
}
