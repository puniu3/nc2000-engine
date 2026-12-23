//! Static-hosted Gym Leader's Castle Refuge WASM runtime.
//!
//! Runs the authoritative `nc2000-engine` (`Ruleset::castle_free()`) battle engine
//! and flagship `nc2000-bot` (`BlindAgent`, `CF-V_net` / `P_net` / `Belief` / `Observer`)
//! directly inside a browser Web Worker, rendering authentic `PS.cgi` Japanese turn logs
//! and snapshots for `refuge/app.js`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use gen2_castle_bot::{
    build_preview_opp_rosters_with_rematch, build_worlds_from_obs_full, get_global_vnet_arc,
    materialize_world, parse_pool_teams_json, search_open_is_duct, BattleShardWorker,
    BattleSliceSession, BeliefDagBot, BeliefPool as CastleBeliefPool,
    BotDecision as CastleBotDecision, IsDuctConfig, IsDuctRootDoSession, LeafKind, OwnTeamState,
    PreviewCellResult, PreviewCellTask, PreviewCellWorker, PreviewConfig, PreviewSliceSession,
    RootDoConfig, RootDoWaveCmd, ShardWaveExecCmd, ShardWaveExecOut, WorldBuilderConfig,
    WorldParticle, WorldSet, WorldShardPlan,
};
use gen2_castle_engine::dex_data::{
    hidden_power_from_name, item_from_name, move_from_name, species_from_name, ITEM_NONE,
    MOVE_HIDDENPOWER, MOVE_KEYS, MOVE_NONE, MOVE_STRUGGLE, SPECIES_KEYS, SPECIES_OBS_META,
    SPECIES_TABLE, TYPE_FIGHTING,
};
use gen2_castle_engine::state::{Status as CastleStatus, Winner as CastleWinner};
use gen2_castle_engine::step::step_noop;
use gen2_castle_engine::{Action as CastleAction, FastRng as CastleFastRng, MonStatic as CastleMonStatic};
use nc2000_bot::player::{find_choice, PlayerChannel};
use nc2000_bot::preview::MetaPool;
use nc2000_bot::{ProtocolAgent, RmConfig, SplitMix64};
use nc2000_engine::battle::{Outcome, PokemonSet, SearchChoice};
use nc2000_engine::dex::{toid, Dex, MoveId};
use nc2000_engine::replay::Replay;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::{Battle, Gender, RequestKind, Status};
use nc2000_engine::validate::{canonicalize_team_with_ruleset, Learnsets};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

/// Wire schema version shared with `refuge/wasm-backend.js` to fail loud on mixed cached releases.
pub const REFUGE_SCHEMA_VERSION: u32 = 5;

const MAX_TOTAL_LEVEL_CAP: u32 = 155;

const DEX_JSON: &str = include_str!("../../../data/gen2stadium2.json");
const LEARNSETS_JSON: &str = include_str!("../../../data/learnsets-gen2.json");
const I18N_JA_JSON: &str = include_str!("../../../data/i18n-ja.json");
const BELIEF_POOL_JSON: &str = include_str!("../../../data/belief-pool-v3/belief-pool.json");
const TEAM_POOL_JSON: &str = include_str!("../../../data/team-pool-v5/team-pool.json");
const LIVE_SEARCH_JSON: &str = include_str!("../../../data/live-search.json");
const SEARCH_PROFILES_JSON: &str = include_str!("../../../data/search-profiles.json");

#[derive(Deserialize)]
struct LiveSearchCfg {
    battle: HashMap<String, u32>,
    #[serde(rename = "unknownPreview")]
    unknown_preview: u32,
}

#[derive(Deserialize)]
struct SearchProfileEntry {
    c: f64,
}

#[derive(Deserialize)]
struct SearchProfilesCfg {
    blind: SearchProfileEntry,
}

#[derive(Deserialize)]
struct RawI18nJa {
    species: HashMap<String, String>,
    moves: HashMap<String, String>,
    items: HashMap<String, String>,
}

#[derive(Deserialize)]
struct RawTeamPool {
    teams: Vec<RawPoolTeam>,
}

#[derive(Clone, Deserialize)]
struct RawPoolTeam {
    id: String,
    #[serde(rename = "variantCluster", default)]
    variant_cluster: Option<String>,
    #[serde(rename = "drawWeight", default = "default_weight")]
    draw_weight: f64,
    sets: Vec<PokemonSet>,
}

impl RawPoolTeam {
    fn cluster_key(&self) -> &str {
        self.variant_cluster.as_deref().unwrap_or(&self.id)
    }
}

fn default_weight() -> f64 {
    1.0
}

struct SharedAssets {
    dex: Dex,
    learnsets: Learnsets,
    i18n: RawI18nJa,
    meta_pool: Arc<MetaPool>,
    castle_pool: Arc<CastleBeliefPool>,
    team_pool: Vec<RawPoolTeam>,
    prod_search_c: f64,
    prod_battle_adaptive_cap: u32,
    prod_preview_iters: u32,
}

fn assets() -> &'static SharedAssets {
    static ASSETS: OnceLock<SharedAssets> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let dex = Dex::from_json(DEX_JSON).expect("embedded gen2stadium2.json");
        let learnsets =
            Learnsets::from_json(LEARNSETS_JSON).expect("embedded learnsets-gen2.json");
        let i18n: RawI18nJa = serde_json::from_str(I18N_JA_JSON).expect("embedded i18n-ja.json");
        let meta_pool: MetaPool =
            serde_json::from_str(BELIEF_POOL_JSON).expect("embedded belief-pool-v3.json");
        let castle_teams = parse_pool_teams_json(BELIEF_POOL_JSON)
            .expect("parse embedded belief-pool-v3 for gen2-castle-bot");
        let castle_pool = CastleBeliefPool::with_embedded_priors(castle_teams);
        let raw_pool: RawTeamPool =
            serde_json::from_str(TEAM_POOL_JSON).expect("embedded team-pool-v5.json");
        let live_search: LiveSearchCfg =
            serde_json::from_str(LIVE_SEARCH_JSON).expect("embedded live-search.json");
        let profiles: SearchProfilesCfg =
            serde_json::from_str(SEARCH_PROFILES_JSON).expect("embedded search-profiles.json");
        let prod_battle_adaptive_cap = live_search
            .battle
            .get("adaptive")
            .copied()
            .unwrap_or(1_000_000)
            .max(200);
        let prod_preview_iters = live_search.unknown_preview.max(200);
        SharedAssets {
            dex,
            learnsets,
            i18n,
            meta_pool: Arc::new(meta_pool),
            castle_pool: Arc::new(castle_pool),
            team_pool: raw_pool.teams,
            prod_search_c: profiles.blind.c,
            prod_battle_adaptive_cap,
            prod_preview_iters,
        }
    })
}

/// Frontend `refuge/pd0.js` mon specification sent from JS.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JsMonSpec {
    pub species_id: String,
    pub level: u8,
    #[serde(default)]
    pub item_id: String,
    pub moves: Vec<String>,
    #[serde(default)]
    pub ppups: Vec<u8>,
    #[serde(default = "default_ko")]
    pub ko: String,
    #[serde(default = "default_dos")]
    pub dos: Vec<u16>,
}

fn default_ko() -> String {
    "FFFF".to_string()
}

fn default_dos() -> Vec<u16> {
    vec![63, 63, 63, 63, 63]
}

fn parse_ko_strict(ko: &str) -> Result<[u8; 4], String> {
    let bytes = ko.trim().as_bytes();
    if bytes.len() != 4 {
        return Err(format!("個体値は4桁の16進数(0〜F)で指定してください: {ko}"));
    }
    let mut out = [0u8; 4];
    for i in 0..4 {
        out[i] = match bytes[i] {
            b'0'..=b'9' => bytes[i] - b'0',
            b'a'..=b'f' => bytes[i] - b'a' + 10,
            b'A'..=b'F' => bytes[i] - b'A' + 10,
            _ => return Err(format!("個体値は4桁の16進数(0〜F)で指定してください: {ko}")),
        };
    }
    Ok(out)
}

fn js_mon_to_pokemon_set(
    dex: &Dex,
    m: &JsMonSpec,
    unique_nick: Option<String>,
) -> Result<(PokemonSet, Vec<u8>, String), String> {
    if m.level == 0 || m.level > 100 {
        return Err(format!("レベルは1〜100で指定してください: {}", m.level));
    }
    let sp_id = dex
        .species
        .id(&toid(&m.species_id))
        .ok_or_else(|| format!("不明な種族です: {}", m.species_id))?;
    let sp = dex.species.get(sp_id);

    let [atk_dv, def_dv, spe_dv, spc_dv] = parse_ko_strict(&m.ko)?;
    let hp_dv = ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1);
    let mut ivs = BTreeMap::new();
    ivs.insert("hp".to_string(), hp_dv * 2);
    ivs.insert("atk".to_string(), atk_dv * 2);
    ivs.insert("def".to_string(), def_dv * 2);
    ivs.insert("spa".to_string(), spc_dv * 2);
    ivs.insert("spd".to_string(), spc_dv * 2);
    ivs.insert("spe".to_string(), spe_dv * 2);

    if m.dos.len() != 5 {
        return Err(format!("努力値は5項目で指定してください: {:?}", m.dos));
    }
    let mut dos = [0u16; 5];
    for (i, &v) in m.dos.iter().enumerate() {
        if v > 63 {
            return Err(format!("努力値は0〜63で指定してください: {v}"));
        }
        dos[i] = v;
    }
    let mut evs = BTreeMap::new();
    evs.insert("hp".to_string(), dos[0] * 4 + 3);
    evs.insert("atk".to_string(), dos[1] * 4 + 3);
    evs.insert("def".to_string(), dos[2] * 4 + 3);
    evs.insert("spa".to_string(), dos[4] * 4 + 3);
    evs.insert("spd".to_string(), dos[4] * 4 + 3);
    evs.insert("spe".to_string(), dos[3] * 4 + 3);

    if m.moves.len() > 4 {
        return Err(format!("技は最大4つまでです ({})", m.moves.len()));
    }
    let mut moves = Vec::with_capacity(4);
    let mut move_ppups = Vec::with_capacity(4);
    let mut seen_moves: HashSet<MoveId> = HashSet::new();
    for (i, raw) in m.moves.iter().enumerate() {
        let mid = toid(raw);
        if mid.is_empty() {
            continue;
        }
        let move_id = dex
            .moves
            .id(&mid)
            .ok_or_else(|| format!("不明な技です: {raw}"))?;
        let canon_id = dex.canonical_move_id(move_id);
        if !seen_moves.insert(canon_id) {
            return Err(format!("同じ技が重複しています: {raw}"));
        }
        let ppup = m.ppups.get(i).copied().unwrap_or(3);
        if ppup > 3 {
            return Err(format!("ポイントアップは0〜3で指定してください: {ppup}"));
        }
        let ms = dex.move_static(canon_id);
        let eff_ppup = if ms.no_pp_boosts { 0 } else { ppup };
        moves.push(dex.moves.get(move_id).name.clone());
        move_ppups.push(eff_ppup);
    }
    if moves.is_empty() {
        return Err(format!("技が1つも設定されていません: {}", m.species_id));
    }

    let raw_item_id = toid(&m.item_id);
    let item = if raw_item_id.is_empty() {
        String::new()
    } else if dex.castle_item_id(&raw_item_id).is_some() {
        if let Some(iid) = dex.items.id(&raw_item_id) {
            dex.items.get(iid).name.clone()
        } else {
            raw_item_id.clone()
        }
    } else {
        return Err(format!("未対応のアイテムです: {}", m.item_id));
    };

    let has_frustration = moves.iter().any(|mv| toid(mv) == "frustration");

    let set = PokemonSet {
        name: unique_nick.unwrap_or_else(|| sp.name.clone()),
        species: sp.name.clone(),
        item,
        ability: String::new(),
        moves,
        level: m.level,
        evs: Some(evs),
        ivs: Some(ivs),
        happiness: Some(if has_frustration { 0 } else { 255 }),
        gender: None,
    };
    Ok((set, move_ppups, raw_item_id))
}

fn pokemon_set_to_js_roster(set: &PokemonSet, override_item_id: Option<&str>) -> Value {
    let iv = |k: &str, fb: Option<&str>| -> u8 {
        set.ivs
            .as_ref()
            .and_then(|m| m.get(k).copied().or_else(|| fb.and_then(|f| m.get(f).copied())))
            .unwrap_or(31)
    };
    let atk_dv = (iv("atk", None) / 2).min(15);
    let def_dv = (iv("def", None) / 2).min(15);
    let spe_dv = (iv("spe", None) / 2).min(15);
    let spc_dv = (iv("spa", Some("spd")) / 2).min(15);
    let ko = format!("{atk_dv:X}{def_dv:X}{spe_dv:X}{spc_dv:X}");
    let item_id = match override_item_id {
        Some(id) => id.to_string(),
        None => toid(&set.item),
    };
    json!({
        "speciesId": toid(&set.species),
        "level": set.level,
        "itemId": item_id,
        "ko": ko,
    })
}

fn strip_internal_nick(raw: &str) -> &str {
    raw.split_once('#').map_or(raw, |(base, _)| base)
}

fn jp_species(i18n: &RawI18nJa, dex: &Dex, raw_id_or_name: &str) -> String {
    let clean = strip_internal_nick(raw_id_or_name);
    let id = toid(clean);
    if let Some(jp) = i18n.species.get(&id) {
        return jp.clone();
    }
    if let Some(sid) = dex.species.id(&id) {
        let canonical = dex.species.key(sid);
        if let Some(jp) = i18n.species.get(canonical) {
            return jp.clone();
        }
        return dex.species.get(sid).name.clone();
    }
    clean.to_string()
}

fn jp_move(i18n: &RawI18nJa, dex: &Dex, raw_id_or_name: &str) -> String {
    let mut id = toid(raw_id_or_name);
    if id == "recharge" {
        return "反動で動けない".to_string();
    }
    if id.starts_with("hiddenpower") {
        return "めざめるパワー".to_string();
    }
    if let Some(jp) = i18n.moves.get(&id) {
        return jp.clone();
    }
    if let Some(mid) = dex.moves.id(&id) {
        id = dex.moves.key(mid).to_string();
        if let Some(jp) = i18n.moves.get(&id) {
            return jp.clone();
        }
        return dex.moves.get(mid).name.clone();
    }
    raw_id_or_name.to_string()
}

fn jp_item(i18n: &RawI18nJa, dex: &Dex, raw_id_or_name: &str) -> String {
    let id = toid(raw_id_or_name);
    if id.is_empty() {
        return String::new();
    }
    // Authentic Gym Leader's Castle item names take precedence over generic labels.
    match id.as_str() {
        "mail" | "flowermail" => return "はながらメール".to_string(),
        "sportball" | "parkball" => return "パークボール".to_string(),
        "surfmail" => return "なみのりメール".to_string(),
        "litebluemail" => return "みずいろメール".to_string(),
        "portraitmail" => return "にがおえメール".to_string(),
        "lovelymail" => return "ラブリーメール".to_string(),
        "eonmail" => return "ブイブイメール".to_string(),
        "morphmail" => return "へんしんメール".to_string(),
        "blueskymail" => return "あおぞらメール".to_string(),
        "musicmail" => return "おんぷメール".to_string(),
        "miragemail" => return "まぼろしメール".to_string(),
        _ => {}
    }
    if let Some(jp) = i18n.items.get(&id) {
        return jp.clone();
    }
    if let Some(iid) = dex.items.id(&id) {
        dex.items.get(iid).name.clone()
    } else {
        raw_id_or_name.to_string()
    }
}

fn jp_type(raw_type: &str) -> &str {
    match raw_type.trim() {
        "Normal" => "ノーマル",
        "Fire" => "ほのお",
        "Water" => "みず",
        "Electric" => "でんき",
        "Grass" => "くさ",
        "Ice" => "こおり",
        "Fighting" => "かくとう",
        "Poison" => "どく",
        "Ground" => "じめん",
        "Flying" => "ひこう",
        "Psychic" => "エスパー",
        "Bug" => "むし",
        "Rock" => "いわ",
        "Ghost" => "ゴースト",
        "Dragon" => "ドラゴン",
        "Dark" => "あく",
        "Steel" => "はがね",
        other => other,
    }
}

fn jp_stat(stat: &str) -> &'static str {
    match stat {
        "atk" => "こうげき",
        "def" => "ぼうぎょ",
        "spa" => "とくこう",
        "spd" => "とくぼう",
        "spe" => "すばやさ",
        "accuracy" => "めいちゅうりつ",
        "evasion" => "かいひりつ",
        _ => "のうりょく",
    }
}

fn gender_jp(g: Gender) -> &'static str {
    match g {
        Gender::M => "♂",
        Gender::F => "♀",
        Gender::N => "",
    }
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn display_width(s: &str) -> usize {
    s.chars().map(|c| if c as u32 <= 0x7f { 1 } else { 2 }).sum()
}

fn pad_castle(s: &str, width: usize) -> String {
    let w = display_width(s);
    if w < width {
        format!("{}{}", s, " ".repeat(width - w))
    } else {
        s.to_string()
    }
}

fn parse_hp_token(token: &str) -> Option<(i32, Option<i32>)> {
    let first = token.split_whitespace().next()?;
    if first == "0" {
        return Some((0, None));
    }
    if let Some((cur, max)) = first.split_once('/') {
        let c = cur.parse::<i32>().ok()?;
        let m = max.parse::<i32>().ok()?;
        return Some((c, Some(m)));
    }
    None
}

fn parse_ident(ident: &str) -> Option<(usize, &str)> {
    let (prefix, name) = ident.split_once(": ")?;
    let side = if prefix.starts_with("p1") {
        0
    } else if prefix.starts_with("p2") {
        1
    } else {
        return None;
    };
    Some((side, name))
}

fn extract_from_tag<'a>(parts: &'a [&'a str]) -> Option<&'a str> {
    for p in parts {
        if let Some(rest) = p.strip_prefix("[from] ") {
            return Some(rest);
        }
    }
    None
}

fn has_tag(parts: &[&str], tag: &str) -> bool {
    parts.iter().any(|&p| p == tag)
}

fn draw_bot_team(pool: &[RawPoolTeam], rng: &mut SplitMix64) -> Result<(String, Vec<PokemonSet>), String> {
    if pool.is_empty() {
        return Err("内蔵チームプールが空です".to_string());
    }
    let total: f64 = pool.iter().map(|t| t.draw_weight.max(0.0)).sum();
    if total > 0.0 {
        let mut r = rng.next_f64() * total;
        for t in pool {
            let w = t.draw_weight.max(0.0);
            if r <= w {
                return Ok((t.id.clone(), t.sets.clone()));
            }
            r -= w;
        }
    }
    let last = pool
        .last()
        .ok_or_else(|| "内蔵チームプールが空です".to_string())?;
    Ok((last.id.clone(), last.sets.clone()))
}

struct CastleLogRenderer {
    bot_name: String,
    player_name: String,
    log_cursor: usize,
    active_hp: [i32; 2],
    active_sp: [String; 2],
    active_fainted: [bool; 2],
    last_actor_side: usize,
    pain_split_announced_this_turn: bool,
}

impl CastleLogRenderer {
    fn new(bot_name: String, player_name: String) -> Self {
        Self {
            bot_name,
            player_name,
            log_cursor: 0,
            active_hp: [0, 0],
            active_sp: [String::new(), String::new()],
            active_fainted: [true, true],
            last_actor_side: 0,
            pain_split_announced_this_turn: false,
        }
    }

    fn p_line(&self, side: usize, inner: &str) -> String {
        let align = if side == 0 { "left" } else { "right" };
        format!("<P ALIGN=\"{align}\">{inner}</P>")
    }

    fn p_center(&self, inner: &str) -> String {
        format!("<P ALIGN=\"center\">{inner}</P>")
    }

    fn trainer_name(&self, side: usize) -> &str {
        if side == 0 {
            &self.bot_name
        } else {
            &self.player_name
        }
    }

    fn resolve_sp(&self, side: usize, raw_name: &str, dex: &Dex, i18n: &RawI18nJa) -> String {
        if self.active_sp[side].is_empty() {
            jp_species(i18n, dex, raw_name)
        } else {
            self.active_sp[side].clone()
        }
    }

    fn consume_new_lines(&mut self, log: &[String], dex: &Dex, i18n: &RawI18nJa) -> String {
        let mut out: Vec<String> = Vec::new();
        let mut i = self.log_cursor;
        self.pain_split_announced_this_turn = false;

        while i < log.len() {
            let line = &log[i];
            if line.starts_with("|split|") {
                // Take the first (exact-HP) line and skip the second shared duplicate.
                if i + 1 < log.len() {
                    self.render_line(&log[i + 1], dex, i18n, &mut out);
                }
                i += 3;
                continue;
            }
            self.render_line(line, dex, i18n, &mut out);
            i += 1;
        }
        self.log_cursor = log.len();
        out.join("\n")
    }

    fn render_line(&mut self, line: &str, dex: &Dex, i18n: &RawI18nJa, out: &mut Vec<String>) {
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() < 2 {
            return;
        }
        let tag = parts[1];
        let is_silent = has_tag(&parts[2..], "[silent]");

        match tag {
            "turn" => {
                self.pain_split_announced_this_turn = false;
            }
            "switch" | "drag" => {
                if parts.len() >= 5 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let prev_sp = self.active_sp[side].clone();
                        let was_standing = !prev_sp.is_empty() && !self.active_fainted[side] && self.active_hp[side] > 0;
                        let raw_sp = parts[3].split(',').next().unwrap_or(raw_name);
                        let sp = jp_species(i18n, dex, raw_sp);
                        if let Some((cur, _)) = parse_hp_token(parts[4]) {
                            self.active_hp[side] = cur;
                        }
                        self.active_sp[side] = sp.clone();
                        self.active_fainted[side] = false;
                        let tr = escape_html(self.trainer_name(side));
                        if tag == "drag" {
                            out.push(self.p_line(
                                self.last_actor_side,
                                &format!("<B>{}</B>がひきずりだされた！", escape_html(&sp)),
                            ));
                        } else {
                            let recall = if was_standing {
                                format!("<B>{tr}</B>は<B>{}</B>をひっこめた！<BR>", escape_html(&prev_sp))
                            } else {
                                String::new()
                            };
                            out.push(format!(
                                "{}<BR><BR>",
                                self.p_line(
                                    side,
                                    &format!("{recall}<B>{tr}</B>は<B>{}</B>を繰り出した！", escape_html(&sp))
                                )
                            ));
                        }
                    }
                }
            }
            "move" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        self.last_actor_side = side;
                        self.pain_split_announced_this_turn = false;
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let mv = jp_move(i18n, dex, parts[3]);
                        if !out.is_empty() {
                            out.push("<BR>".to_string());
                        }
                        out.push(self.p_line(
                            side,
                            &format!("<B>{}</B>の<B>{}</B>！", escape_html(&sp), escape_html(&mv)),
                        ));
                    }
                }
            }
            "-prepare" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = escape_html(&self.resolve_sp(side, raw_name, dex, i18n));
                        let mv_id = toid(parts[3]);
                        let msg = match mv_id.as_str() {
                            "fly" => format!("<B>{sp}</B>は空高く飛び上がった！"),
                            "dig" => format!("<B>{sp}</B>は穴を掘った！"),
                            "solarbeam" => format!("<B>{sp}</B>はひかりを吸収した！"),
                            "skullbash" => format!("<B>{sp}</B>は首をひっこめた！"),
                            "skyattack" => format!("<B>{sp}</B>は激しい光に包まれた！"),
                            "razorwind" => format!("<B>{sp}</B>のまわりを空気がうずまく！"),
                            _ => {
                                let mv = escape_html(&jp_move(i18n, dex, parts[3]));
                                format!("<B>{sp}</B>は<B>{mv}</B>の準備をした！")
                            }
                        };
                        out.push(self.p_line(side, &msg));
                    }
                }
            }
            "-damage" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let prev = self.active_hp[side];
                        let cur = parse_hp_token(parts[3]).map(|(c, _)| c).unwrap_or(0);
                        self.active_hp[side] = cur;
                        let extra = &parts[4..];
                        let from = extract_from_tag(extra);
                        let is_trap = has_tag(extra, "[partiallytrapped]");
                        let align_side = if from.is_some() || is_trap {
                            side
                        } else {
                            self.last_actor_side
                        };
                        let sp_esc = escape_html(&sp);
                        let flavor = if is_trap {
                            let trap_mv = from
                                .map(|f| f.trim_start_matches("move: "))
                                .unwrap_or("");
                            match toid(trap_mv).as_str() {
                                "bind" => Some(format!("<B>{sp_esc}</B>はしめつけられている！<BR>")),
                                "wrap" => Some(format!("<B>{sp_esc}</B>はまきつかれている！<BR>")),
                                "firespin" => Some(format!("<B>{sp_esc}</B>はほのおのうずに閉じ込められている！<BR>")),
                                "whirlpool" => Some(format!("<B>{sp_esc}</B>はうずしおに閉じ込められている！<BR>")),
                                "clamp" => Some(format!("<B>{sp_esc}</B>はからではさまれている！<BR>")),
                                _ => Some(format!("<B>{sp_esc}</B>は締め付けのダメージをうけた！<BR>")),
                            }
                        } else {
                            match from {
                                Some(f) if f.eq_ignore_ascii_case("recoil") => {
                                    Some(format!("<B>{sp_esc}</B>は攻撃の反動をうけた！<BR>"))
                                }
                                Some(f)
                                    if f.eq_ignore_ascii_case("highjumpkick")
                                        || f.eq_ignore_ascii_case("jumpkick")
                                        || f.eq_ignore_ascii_case("move: high jump kick")
                                        || f.eq_ignore_ascii_case("move: jump kick") =>
                                {
                                    Some(format!("<B>{sp_esc}</B>はいきおいあまって地面に激突した！<BR>"))
                                }
                                Some("psn") | Some("tox") => {
                                    Some(format!("<B>{sp_esc}</B>は毒のダメージを受けている！<BR>"))
                                }
                                Some("brn") => {
                                    Some(format!("<B>{sp_esc}</B>は火傷のダメージを受けている！<BR>"))
                                }
                                Some(f) if f.eq_ignore_ascii_case("leech seed") => {
                                    Some(format!("<B>{sp_esc}</B>はやどりぎで体力を奪われた！<BR>"))
                                }
                                Some(f) if f.eq_ignore_ascii_case("spikes") => {
                                    Some(format!("<B>{sp_esc}</B>はまきびしのダメージをうけた！<BR>"))
                                }
                                Some(f) if f.eq_ignore_ascii_case("sandstorm") => {
                                    Some(format!("<B>{sp_esc}</B>はすなあらしのダメージを受けている！<BR>"))
                                }
                                Some(f) if f.eq_ignore_ascii_case("curse") => {
                                    Some(format!("<B>{sp_esc}</B>はのろわれている！<BR>"))
                                }
                                Some(f) if f.eq_ignore_ascii_case("confusion") => {
                                    Some(format!("<B>{sp_esc}</B>はわけもわからず自分を攻撃した！<BR>"))
                                }
                                Some(f) if f.eq_ignore_ascii_case("nightmare") => {
                                    Some(format!("<B>{sp_esc}</B>はあくむにうなされている！<BR>"))
                                }
                                Some(f) if f.eq_ignore_ascii_case("bellydrum") || f.eq_ignore_ascii_case("move: belly drum") => {
                                    Some(format!("<B>{sp_esc}</B>は体力を削ってこうげきを最大まで上げた！<BR>"))
                                }
                                Some(f) if f.eq_ignore_ascii_case("move: future sight") || f.eq_ignore_ascii_case("futuresight") => {
                                    Some(format!("<B>{sp_esc}</B>にみらいよちの攻撃が当たった！<BR>"))
                                }
                                _ => None,
                            }
                        };
                        let hp_line = format!("<B>{sp_esc}</B>の HP {prev}→ {cur}");
                        let inner = match flavor {
                            Some(fl) => format!("{fl}{hp_line}"),
                            None => hp_line,
                        };
                        out.push(self.p_line(align_side, &inner));
                    }
                }
            }
            "-heal" => {
                // Note: Rest and Leech Seed emit `[silent]` in PS protocol, so always render HP recovery.
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let prev = self.active_hp[side];
                        let cur = parse_hp_token(parts[3]).map(|(c, _)| c).unwrap_or(prev);
                        self.active_hp[side] = cur;
                        let from = extract_from_tag(&parts[4..]);
                        let sp_esc = escape_html(&sp);
                        let prefix = match from {
                            Some(f) if f.to_ascii_lowercase().contains("leftovers") => {
                                format!("<B>{sp_esc}</B>はたべのこしでＨＰを回復<BR>")
                            }
                            Some(f) if f.eq_ignore_ascii_case("drain") => {
                                format!("<B>{sp_esc}</B>は相手から体力を吸い取った！<BR>")
                            }
                            Some(f) if f.starts_with("item: ") => {
                                let it = jp_item(i18n, dex, f.trim_start_matches("item: "));
                                format!("<B>{sp_esc}</B>は<B>{}</B>でＨＰを回復した！<BR>", escape_html(&it))
                            }
                            _ => format!("<B>{sp_esc}</B>はＨＰを回復した。<BR>"),
                        };
                        out.push(self.p_line(
                            side,
                            &format!("{prefix}<B>{sp_esc}</B>の HP {prev}→ {cur}"),
                        ));
                    }
                }
            }
            "-sethp" => {
                // Pain Split emits `[silent]` on the first mon's `-sethp`; always render both HP changes.
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let prev = self.active_hp[side];
                        let cur = parse_hp_token(parts[3]).map(|(c, _)| c).unwrap_or(prev);
                        self.active_hp[side] = cur;
                        let from = extract_from_tag(&parts[4..]);
                        if from.is_some_and(|f| f.eq_ignore_ascii_case("move: pain split"))
                            && !self.pain_split_announced_this_turn
                        {
                            self.pain_split_announced_this_turn = true;
                            out.push(self.p_line(
                                self.last_actor_side,
                                "おたがいの体力をわかちあった！",
                            ));
                        }
                        out.push(self.p_line(
                            side,
                            &format!("<B>{}</B>の HP {prev}→ {cur}", escape_html(&sp)),
                        ));
                    }
                }
            }
            "-crit" => {
                out.push(self.p_line(
                    self.last_actor_side,
                    "<B><FONT COLOR=\"RED\">急所にあたった！</FONT></B>",
                ));
            }
            "-supereffective" => {
                out.push(self.p_line(self.last_actor_side, "<B>効果抜群だ！</B>"));
            }
            "-resisted" => {
                out.push(self.p_line(self.last_actor_side, "効果はイマイチのようだ…"));
            }
            "-ohko" => {
                out.push(self.p_line(self.last_actor_side, "<B>一撃必殺！</B>"));
            }
            "-hitcount" => {
                if parts.len() >= 4 {
                    let count = escape_html(parts[3].trim());
                    out.push(self.p_line(self.last_actor_side, &format!("{count}回当たった！")));
                }
            }
            "-immune" => {
                if parts.len() >= 3 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        out.push(self.p_line(
                            self.last_actor_side,
                            &format!("<B>{}</B>には効果がないみたいだ…", escape_html(&sp)),
                        ));
                    }
                }
            }
            "-miss" => {
                out.push(self.p_line(self.last_actor_side, "しかし攻撃は外れた！"));
            }
            "-fail" => {
                let extra = if parts.len() > 3 { &parts[3..] } else { &[] };
                let msg = if has_tag(extra, "[weak]") {
                    "しかしＨＰが足りなかった！"
                } else {
                    "しかし、うまくきまらなかった！"
                };
                out.push(self.p_line(self.last_actor_side, msg));
            }
            "-notarget" => {
                out.push(self.p_line(self.last_actor_side, "しかし相手がいなかった！"));
            }
            "-nothing" => {
                out.push(self.p_line(self.last_actor_side, "しかし何も起こらなかった！"));
            }
            "-status" => {
                if !is_silent && parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let msg = match parts[3] {
                            "slp" => "は眠ってしまった！",
                            "par" => "はまひして技が出にくくなった！",
                            "psn" => "はどくをうけた！",
                            "tox" => "はもうどくをうけた！",
                            "brn" => "はやけどをおった！",
                            "frz" => "はこおりついてしまった！",
                            _ => "の状態が変わった！",
                        };
                        out.push(self.p_line(side, &format!("<B>{}</B>{msg}", escape_html(&sp))));
                    }
                }
            }
            "-curestatus" => {
                if !is_silent && parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let msg = match parts[3] {
                            "slp" => "は目を覚ました！",
                            "frz" => "のこおりがとけた！",
                            "par" => "のまひがなおった！",
                            "psn" | "tox" => "のどくがなおった！",
                            "brn" => "のやけどがなおった！",
                            _ => "の状態異常がなおった！",
                        };
                        out.push(self.p_line(side, &format!("<B>{}</B>{msg}", escape_html(&sp))));
                    }
                }
            }
            "-cureteam" => {
                if parts.len() >= 3 {
                    if let Some((side, _)) = parse_ident(parts[2]) {
                        out.push(self.p_line(side, "すずのねがひびきわたった！"));
                    }
                }
            }
            "-boost" | "-unboost" => {
                if !is_silent && parts.len() >= 5 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let st = jp_stat(parts[3]);
                        let amt: i32 = parts[4].parse().unwrap_or(1);
                        let verb = match (tag, amt >= 2) {
                            ("-boost", true) => "がぐーんとあがった！",
                            ("-boost", false) => "があがった！",
                            (_, true) => "ががくっとさがった",
                            (_, false) => "がさがった",
                        };
                        out.push(self.p_line(
                            side,
                            &format!("<B>{}</B>の<B>{st}</B>{verb}", escape_html(&sp)),
                        ));
                    }
                }
            }
            "-clearallboost" => {
                out.push(self.p_line(self.last_actor_side, "すべてのステータス変化がもとに戻った！"));
            }
            "-copyboost" => {
                if parts.len() >= 3 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        out.push(self.p_line(
                            side,
                            &format!("<B>{}</B>は相手の能力変化をコピーした！", escape_html(&sp)),
                        ));
                    }
                }
            }
            "-transform" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let target_sp = if let Some((tside, traw)) = parse_ident(parts[3]) {
                            self.resolve_sp(tside, traw, dex, i18n)
                        } else {
                            jp_species(i18n, dex, parts[3])
                        };
                        out.push(self.p_line(
                            side,
                            &format!(
                                "<B>{}</B>は<B>{}</B>に変身した！",
                                escape_html(&sp),
                                escape_html(&target_sp)
                            ),
                        ));
                        self.active_sp[side] = target_sp;
                    }
                }
            }
            "-item" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let it = jp_item(i18n, dex, parts[3]);
                        let from = extract_from_tag(&parts[4..]);
                        if from.is_some_and(|f| f.eq_ignore_ascii_case("move: thief")) {
                            out.push(self.p_line(
                                side,
                                &format!(
                                    "<B>{}</B>は相手から<B>{}</B>を奪った！",
                                    escape_html(&sp),
                                    escape_html(&it)
                                ),
                            ));
                        }
                    }
                }
            }
            "-enditem" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let item_id = toid(parts[3]);
                        if item_id == "berserkgene" {
                            out.push(self.p_line(
                                side,
                                &format!("<B>{}</B>のはかいのいでんしがさどうした！", escape_html(&sp)),
                            ));
                        } else {
                            let it = jp_item(i18n, dex, parts[3]);
                            out.push(self.p_line(
                                side,
                                &format!(
                                    "<B>{}</B>は<B>{}</B>を使った！",
                                    escape_html(&sp),
                                    escape_html(&it)
                                ),
                            ));
                        }
                    }
                }
            }
            "cant" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let sp_esc = escape_html(&sp);
                        let line_html = match parts[3] {
                            "slp" => format!("<B>{sp_esc}</B>はぐうぐう眠っている！"),
                            "par" => format!("<B>{sp_esc}</B>はしびれて動けない！"),
                            "frz" => format!("<B>{sp_esc}</B>は凍って動けない！"),
                            "flinch" => format!("<B>{sp_esc}</B>はひるんで技が出せない！"),
                            "recharge" => format!("<B>{sp_esc}</B>は反動で動けない！"),
                            "Attract" => format!("<B>{sp_esc}</B>はメロメロで技が出せない！"),
                            "Disable" => {
                                if let Some(raw_mv) = parts.get(4) {
                                    let mv = escape_html(&jp_move(i18n, dex, raw_mv));
                                    format!("<B>{sp_esc}</B>の<B>{mv}</B>は封じられている！")
                                } else {
                                    format!("<B>{sp_esc}</B>の技は封じられている！")
                                }
                            }
                            "nopp" => format!("<B>{sp_esc}</B>の技はＰＰが足りない！"),
                            _ => format!("<B>{sp_esc}</B>は動けない！"),
                        };
                        out.push(self.p_line(side, &line_html));
                    }
                }
            }
            "-singleturn" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let eff = parts[3].trim_start_matches("move: ");
                        if eff == "Endure" {
                            out.push(self.p_line(
                                side,
                                &format!("<B>{}</B>は攻撃をこらえる体制をとった！", escape_html(&sp)),
                            ));
                        }
                    }
                }
            }
            "-singlemove" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let eff = parts[3].trim_start_matches("move: ");
                        let msg = match eff {
                            "Destiny Bond" => Some("は相手を道連れにしようとしている！"),
                            "Rage" => Some("のいかりが高まっている！"),
                            _ => None,
                        };
                        if let Some(m) = msg {
                            out.push(self.p_line(side, &format!("<B>{}</B>{m}", escape_html(&sp))));
                        }
                    }
                }
            }
            "-start" => {
                if !is_silent && parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let sp_esc = escape_html(&sp);
                        let eff = parts[3].trim_start_matches("move: ");
                        let custom = match eff {
                            "Disable" => {
                                if let Some(raw_mv) = parts.get(4) {
                                    let mv = escape_html(&jp_move(i18n, dex, raw_mv));
                                    Some(format!("<B>{sp_esc}</B>の<B>{mv}</B>が封じられた！"))
                                } else {
                                    Some(format!("<B>{sp_esc}</B>の技が封じられた！"))
                                }
                            }
                            "typechange" => {
                                let ty = parts.get(4).map(|t| escape_html(jp_type(t))).unwrap_or_default();
                                if !ty.is_empty() {
                                    Some(format!("<B>{sp_esc}</B>は<B>{ty}</B>タイプに変わった！"))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some(html) = custom {
                            out.push(self.p_line(side, &html));
                        } else {
                            let msg = match eff {
                                "confusion" => Some("は混乱した！"),
                                "Substitute" => Some("は分身をつくりだした！"),
                                "Leech Seed" => Some("にたねをうえつけた！"),
                                "Encore" => Some("はアンコールを受けた！"),
                                "perish3" => Some("のほろびのカウントが3になった！"),
                                "perish2" => Some("のほろびのカウントが2になった！"),
                                "perish1" => Some("のほろびのカウントが1になった！"),
                                "perish0" => Some("のほろびのカウントが0になった！"),
                                "Curse" => Some("はのろいをかけられた！"),
                                "Focus Energy" => Some("ははりきっている！"),
                                "Attract" => Some("はメロメロになった！"),
                                "Foresight" => Some("は正体を見破られた！"),
                                "Mist" => Some("は白い霧に包まれた！"),
                                "Nightmare" => Some("はあくむを見始めた！"),
                                "Bide" => Some("はがまんを始めた！"),
                                "Future Sight" => Some("は未来に攻撃を予知した！"),
                                _ => None,
                            };
                            if let Some(m) = msg {
                                out.push(self.p_line(side, &format!("<B>{sp_esc}</B>{m}")));
                            }
                        }
                    }
                }
            }
            "-end" => {
                if !is_silent && parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let sp_esc = escape_html(&sp);
                        let eff = parts[3].trim_start_matches("move: ");
                        if has_tag(&parts[4..], "[partiallytrapped]") {
                            let mv = escape_html(&jp_move(i18n, dex, eff));
                            out.push(self.p_line(side, &format!("<B>{sp_esc}</B>は<B>{mv}</B>から解放された！")));
                        } else {
                            let msg = match eff {
                                "confusion" => Some("の混乱がとけた！"),
                                "Substitute" => Some("の分身はきえてしまった…"),
                                "Disable" => Some("のかなしばりがとけた！"),
                                "Encore" => Some("のアンコール状態がとけた！"),
                                "Bide" => Some("のがまんが解けた！"),
                                "Future Sight" => Some("のみらいよちの攻撃！"),
                                "Leech Seed" => Some("のやどりぎのタネが吹き飛んだ！"),
                                _ => None,
                            };
                            if let Some(m) = msg {
                                out.push(self.p_line(side, &format!("<B>{sp_esc}</B>{m}")));
                            }
                        }
                    }
                }
            }
            "-activate" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        let sp_esc = escape_html(&sp);
                        let eff = parts[3];
                        let eff_bare = eff.trim_start_matches("move: ");
                        let html = match eff {
                            "Protect" | "move: Protect" => {
                                Some(format!("<B>{sp_esc}</B>は攻撃から身を守った！"))
                            }
                            "item: Quick Claw" => {
                                Some(format!("<B>{sp_esc}</B>はせんせいのツメで先制した！"))
                            }
                            "item: Focus Band" => {
                                Some(format!("<B>{sp_esc}</B>はきあいのハチマキで持ちこたえた！"))
                            }
                            "item: Mystery Berry" => {
                                if let Some(raw_mv) = parts.get(4) {
                                    let mv = escape_html(&jp_move(i18n, dex, raw_mv));
                                    Some(format!("<B>{sp_esc}</B>はふしぎなきのみで<B>{mv}</B>のＰＰを回復した！"))
                                } else {
                                    Some(format!("<B>{sp_esc}</B>はふしぎなきのみでＰＰを回復した！"))
                                }
                            }
                            "confusion" => Some(format!("<B>{sp_esc}</B>は混乱している！")),
                            "Substitute" => {
                                if parts.get(4).copied() == Some("[damage]") {
                                    Some(format!("<B>{sp_esc}</B>にかわって分身が攻撃を受けた！"))
                                } else {
                                    Some(format!("<B>{sp_esc}</B>の分身が攻撃を防いだ！"))
                                }
                            }
                            "move: Destiny Bond" => Some(format!("<B>{sp_esc}</B>は相手を道連れにした！")),
                            "move: Endure" => Some(format!("<B>{sp_esc}</B>は攻撃をこらえた！")),
                            "move: Mist" => Some(format!("<B>{sp_esc}</B>は白い霧に守られている！")),
                            "move: Safeguard" => Some(format!("<B>{sp_esc}</B>は神秘のベールに守られている！")),
                            "move: Bide" => Some(format!("<B>{sp_esc}</B>はがまんしている！")),
                            "move: Attract" => Some(format!("<B>{sp_esc}</B>はメロメロだ！")),
                            "trapped" | "move: Mean Look" | "move: Spider Web" => {
                                Some(format!("<B>{sp_esc}</B>は逃げられなくなった！"))
                            }
                            "move: Lock-On" | "move: Mind Reader" => {
                                Some(format!("<B>{sp_esc}</B>は照準を合わせた！"))
                            }
                            "move: Magnitude" => {
                                let mag = parts.get(4).map(|s| escape_html(s)).unwrap_or_default();
                                Some(format!("マグニチュード{mag}！"))
                            }
                            "move: Beat Up" => Some(format!("<B>{sp_esc}</B>の攻撃！")),
                            "move: Spite" => {
                                let mv = parts.get(4).map(|m| escape_html(&jp_move(i18n, dex, m))).unwrap_or_default();
                                let n = parts.get(5).map(|s| escape_html(s)).unwrap_or_default();
                                Some(format!("<B>{sp_esc}</B>の<B>{mv}</B>のＰＰが{n}減った！"))
                            }
                            "move: Mimic" => {
                                let mv = parts.get(4).map(|m| escape_html(&jp_move(i18n, dex, m))).unwrap_or_default();
                                Some(format!("<B>{sp_esc}</B>は<B>{mv}</B>をコピーした！"))
                            }
                            "move: Sketch" => {
                                let mv = parts.get(4).map(|m| escape_html(&jp_move(i18n, dex, m))).unwrap_or_default();
                                Some(format!("<B>{sp_esc}</B>は<B>{mv}</B>をスケッチした！"))
                            }
                            _ => match toid(eff_bare).as_str() {
                                "bind" | "wrap" | "firespin" | "whirlpool" | "clamp" => {
                                    let mv = escape_html(&jp_move(i18n, dex, eff_bare));
                                    Some(format!("<B>{sp_esc}</B>は<B>{mv}</B>に閉じ込められた！"))
                                }
                                _ => None,
                            },
                        };
                        if let Some(inner) = html {
                            out.push(self.p_line(side, &inner));
                        }
                    }
                }
            }
            "-fieldactivate" => {
                if parts.len() >= 3 {
                    match parts[2] {
                        "move: Perish Song" => {
                            out.push(self.p_center("おたがいのポケモンは３ターン後にほろんでしまう！"));
                        }
                        "move: Pay Day" => {
                            out.push(self.p_line(self.last_actor_side, "あたりに小判が散らばった！"));
                        }
                        _ => {}
                    }
                }
            }
            "-sidestart" | "-sideend" => {
                if parts.len() >= 4 {
                    let side = if parts[2].starts_with("p1") { 0 } else { 1 };
                    let cond = parts[3].trim_start_matches("move: ");
                    let jp = match cond {
                        "Spikes" => "まきびし",
                        "Reflect" => "リフレクター",
                        "Light Screen" => "ひかりのかべ",
                        "Safeguard" => "しんぴのまもり",
                        other => other,
                    };
                    let verb = if tag == "-sidestart" {
                        "の効果が現れた！"
                    } else {
                        "の効果が切れた。"
                    };
                    out.push(self.p_line(side, &format!("<B>{}</B>{verb}", escape_html(jp))));
                }
            }
            "-weather" => {
                if parts.len() >= 3 {
                    let is_upkeep = has_tag(&parts[3..], "[upkeep]");
                    let msg = if is_upkeep {
                        match parts[2] {
                            "SunnyDay" => Some("日差しが強い！"),
                            "RainDance" => Some("雨が降り続いている！"),
                            "Sandstorm" => Some("砂嵐が吹き荒れている！"),
                            _ => None,
                        }
                    } else {
                        match parts[2] {
                            "SunnyDay" => Some("日差しが強くなった！"),
                            "RainDance" => Some("雨が降り始めた！"),
                            "Sandstorm" => Some("砂嵐が吹き始めた！"),
                            "none" => Some("天気が元に戻った。"),
                            _ => None,
                        }
                    };
                    if let Some(m) = msg {
                        out.push(self.p_center(m));
                    }
                }
            }
            "-message" | "message" => {
                if parts.len() >= 3 {
                    let raw = parts[2];
                    let msg = if raw.contains("Sleep Clause violated") {
                        Some("スリープクローズ違反により反則負け！")
                    } else if raw.contains("Sleep Clause") {
                        Some("スリープクローズが発動した！")
                    } else if raw.contains("Freeze Clause") {
                        Some("フリーズクローズが発動した！")
                    } else if raw.contains("turn limit") {
                        Some("1000ターンに達したため引き分け！")
                    } else {
                        None
                    };
                    if let Some(m) = msg {
                        out.push(self.p_center(m));
                    }
                }
            }
            "faint" => {
                if parts.len() >= 3 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = self.resolve_sp(side, raw_name, dex, i18n);
                        self.active_hp[side] = 0;
                        self.active_fainted[side] = true;
                        out.push(self.p_line(side, &format!("<BR><B>{}</B>は倒れた。。", escape_html(&sp))));
                    }
                }
            }
            _ => {}
        }
    }
}

fn export_p1_protocol_lines(log: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(log.len());
    let mut i = 0usize;
    while i < log.len() {
        let line = &log[i];
        if let Some(side_id) = line.strip_prefix("|split|") {
            if side_id == "p1" {
                if let Some(secret) = log.get(i + 1) {
                    out.push(secret.clone());
                }
            } else if let Some(shared) = log.get(i + 2) {
                out.push(shared.clone());
            }
            i += 3;
            continue;
        }
        out.push(line.clone());
        i += 1;
    }
    out
}

fn build_js_party_sets(
    a: &SharedAssets,
    mons: &[JsMonSpec],
    party_label: &str,
) -> Result<(Vec<PokemonSet>, Vec<Vec<u8>>, Vec<String>), String> {
    if mons.len() < 3 || mons.len() > 6 {
        return Err(format!(
            "{party_label}は3〜6匹で指定してください ({}匹)",
            mons.len()
        ));
    }

    // Count species frequency so duplicate-species teams get distinct internal nicknames
    // for ProtocolTracker while CastleLogRenderer continues showing clean species names.
    let mut sp_counts: HashMap<String, usize> = HashMap::new();
    for m in mons {
        *sp_counts.entry(toid(&m.species_id)).or_insert(0) += 1;
    }
    let mut sp_seen: HashMap<String, usize> = HashMap::new();

    let mut sets = Vec::with_capacity(mons.len());
    let mut ppups_list: Vec<Vec<u8>> = Vec::with_capacity(mons.len());
    let mut item_ids = Vec::with_capacity(mons.len());
    for m in mons {
        let sid = toid(&m.species_id);
        let nick = if sp_counts.get(&sid).copied().unwrap_or(0) > 1 {
            let occ = sp_seen.entry(sid.clone()).or_insert(0);
            *occ += 1;
            let base_name = a
                .dex
                .species
                .id(&sid)
                .map(|id| a.dex.species.get(id).name.as_str())
                .unwrap_or(m.species_id.as_str());
            Some(format!("{base_name}#{occ}"))
        } else {
            None
        };
        let (set, ppups, raw_item_id) = js_mon_to_pokemon_set(&a.dex, m, nick)?;
        sets.push(set);
        ppups_list.push(ppups);
        item_ids.push(raw_item_id);
    }

    // Verify at least one legal 3-mon selection exists under the 155 total-level cap.
    let mut sorted_levels: Vec<u32> = sets.iter().map(|s| s.level as u32).collect();
    sorted_levels.sort_unstable();
    let min_triple_sum: u32 = sorted_levels.iter().take(3).sum();
    if min_triple_sum > MAX_TOTAL_LEVEL_CAP {
        return Err(format!(
            "{party_label}はどの3匹を選んでもレベル合計が{MAX_TOTAL_LEVEL_CAP}を超えてしまいます（最小3匹合計：{min_triple_sum}）。"
        ));
    }

    Ok((sets, ppups_list, item_ids))
}

fn castle_mon_from_pokemon_set(set: &PokemonSet) -> CastleMonStatic {
    let species = species_from_name(&set.species).unwrap_or(0);
    let level = set.level.clamp(1, 100);
    let item = if set.item.is_empty() {
        ITEM_NONE
    } else {
        item_from_name(&set.item).unwrap_or(ITEM_NONE)
    };
    let mut moves = [MOVE_NONE; 4];
    let mut explicit_hp: Option<(u8, Option<u8>)> = None;
    let mut has_frustration = false;
    for (i, mv_str) in set.moves.iter().take(4).enumerate() {
        if let Some(mid) = move_from_name(mv_str) {
            moves[i] = mid;
            if mid == MOVE_HIDDENPOWER {
                if let Some((ty, pw)) = hidden_power_from_name(mv_str) {
                    explicit_hp = Some((ty, pw));
                }
            }
            if mv_str.eq_ignore_ascii_case("frustration") {
                has_frustration = true;
            }
        }
    }
    let iv_val = |k: &str, fb: Option<&str>| -> u8 {
        set.ivs
            .as_ref()
            .and_then(|m| {
                m.get(k)
                    .copied()
                    .or_else(|| fb.and_then(|fk| m.get(fk).copied()))
            })
            .unwrap_or(30)
    };
    let ev_lvl = |k: &str, fb: Option<&str>| -> u8 {
        let raw = set
            .evs
            .as_ref()
            .and_then(|m| {
                m.get(k)
                    .copied()
                    .or_else(|| fb.and_then(|fk| m.get(fk).copied()))
            })
            .unwrap_or(255);
        ((raw / 4).min(63)) as u8
    };
    let atk_dv = (iv_val("atk", None) / 2).min(15);
    let def_dv = (iv_val("def", None) / 2).min(15);
    let spe_dv = (iv_val("spe", None) / 2).min(15);
    let spc_dv = (iv_val("spa", Some("spd")) / 2).min(15);
    let hp_dv = ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1);
    let (hp_type, hp_power) = if let Some((ty, pw)) = explicit_hp {
        (ty, pw.unwrap_or(70))
    } else {
        let ty = TYPE_FIGHTING + (((atk_dv & 3) << 2) | (def_dv & 3));
        let top = ((atk_dv >> 3) << 3) | ((def_dv >> 3) << 2) | ((spe_dv >> 3) << 1) | (spc_dv >> 3);
        let pw = ((5 * top + (spc_dv & 3)) / 2 + 31) as u8;
        (ty, pw)
    };
    let gender = match set.gender.as_deref() {
        Some("M") | Some("m") => 1,
        Some("F") | Some("f") => 2,
        _ => {
            let meta = SPECIES_OBS_META[species as usize];
            if meta.fixed_gender != 0 {
                if meta.fixed_gender == 3 { 0 } else { meta.fixed_gender }
            } else if atk_dv < meta.female_thresh_16 {
                2
            } else {
                1
            }
        }
    };
    let sp = SPECIES_TABLE[species as usize];
    let meta = SPECIES_OBS_META[species as usize];
    let lv = level as u32;
    let calc_other = |b: u8, dv: u8, eff: u8| -> u16 {
        (((2 * b as u32 + 2 * dv as u32 + eff as u32) * lv) / 100 + 5) as u16
    };
    let max_hp = (((2 * sp.base_hp as u32 + 2 * hp_dv as u32 + ev_lvl("hp", None) as u32) * lv)
        / 100
        + lv
        + 10) as u16;
    let stats = [
        calc_other(sp.base_atk, atk_dv, ev_lvl("atk", None)),
        calc_other(sp.base_def, def_dv, ev_lvl("def", None)),
        calc_other(meta.base_spa, spc_dv, ev_lvl("spa", Some("spd"))),
        calc_other(meta.base_spd, spc_dv, ev_lvl("spd", Some("spa"))),
        calc_other(sp.base_spe, spe_dv, ev_lvl("spe", None)),
    ];
    let happiness = set
        .happiness
        .unwrap_or(if has_frustration { 0 } else { 255 });
    CastleMonStatic::new(
        species, level, max_hp, stats, moves, item, gender, hp_type, hp_power, happiness,
    )
}

struct CastleStepStatus {
    done: bool,
    iterations: u32,
    target: u32,
    is_preview: bool,
}

enum RefugePendingSession {
    Active(BattleSliceSession),
    /// Stage-1-only preview (`stage2_iters == 0`, used by small unit-test budgets) that
    /// preserves step-wise `ponder_step` progress accounting without delaying Stage-2 preview.
    Stage1Preview {
        session: BattleSliceSession,
        progress: u32,
        target: u32,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParallelKind {
    Preview,
    Battle,
}

struct ParallelDispatchCtx {
    kind: ParallelKind,
    init_bytes: Vec<u8>,
    battle_plans: Vec<WorldShardPlan>,
    pending_battle_cmd: Option<RootDoWaveCmd>,
}

/// Information-symmetric `gen2-castle-bot` adapter for Refuge (`RefugeCore` & `EvalMatch`),
/// strictly reading only player-visible `PlayerChannel` protocol lines + own private request.
struct Gen2CastleRefugeAgent {
    side: usize,
    channel: PlayerChannel,
    bot: BeliefDagBot,
    battle_iters: u32,
    preview_iters: u32,
    pending_session: Option<RefugePendingSession>,
    pending_decision: Option<CastleBotDecision>,
    pending_is_preview: bool,
    parallel_ctx: Option<ParallelDispatchCtx>,
    last_value: f64,
    last_iters: u32,
}

impl Gen2CastleRefugeAgent {
    fn new(
        side: usize,
        own_sets: &[PokemonSet],
        pool: &CastleBeliefPool,
        seed: u64,
        battle_iters: u32,
        preview_iters: u32,
        adaptive: bool,
    ) -> Self {
        let cfg = IsDuctConfig {
            iterations: battle_iters.max(1),
            ucb_c: 0.40,
            max_tt_nodes: (battle_iters as usize).clamp(72_000, 524_288),
            leaf_kind: LeafKind::CfV8,
            hp_buckets: 16,
            use_interior_puct: true,
            use_root_bayes_lp: true,
            delegate_1v1_to_dag: true,
            use_root_do: adaptive,
            use_endgame_root: true,
            ..IsDuctConfig::default()
        };
        let wb = WorldBuilderConfig {
            k_worlds: 16,
            ..WorldBuilderConfig::default()
        };
        let mut bot = BeliefDagBot::with_is_duct_configs(side, seed, pool.clone(), cfg, wb);
        bot.set_exact_hp_feed(true);
        bot.set_preview_config(Some(PreviewConfig {
            leaf_kind: LeafKind::CfV8,
            k_worlds: 6,
            stage2_iters: 2_400,
            stage2_top_k: 16,
            do_guard_rounds: 2,
            ..PreviewConfig::default()
        }));
        bot.set_preview_budget_scaled(preview_iters);
        bot.set_auto_stage1_preview_belief(true);
        let roster: Vec<CastleMonStatic> = own_sets.iter().map(castle_mon_from_pokemon_set).collect();
        if !roster.is_empty() {
            bot.set_own_roster(&roster);
        }
        Self {
            side,
            channel: PlayerChannel::new(side),
            bot,
            battle_iters: battle_iters.max(1),
            preview_iters,
            pending_session: None,
            pending_decision: None,
            pending_is_preview: false,
            parallel_ctx: None,
            last_value: 0.5,
            last_iters: 0,
        }
    }

    fn sync_channel(&mut self, battle: &mut Battle, dex: &Dex) -> Result<Value, String> {
        let frame = self.channel.frame(battle, dex)?;
        for line in &frame.lines {
            self.bot.push_line(line);
        }
        Ok(frame.request)
    }

    fn set_rematch_history(&mut self, history: &[Vec<String>]) -> bool {
        let ok = self.bot.set_rematch_history_candidates(history);
        if ok {
            self.cancel_decision();
        }
        ok
    }

    fn set_rematch_protocol_lines(&mut self, lines: &[String]) -> bool {
        let ok = self.bot.set_rematch_protocol_lines(self.side, lines);
        if ok {
            self.cancel_decision();
        }
        ok
    }

    fn rematch_active(&self) -> bool {
        self.bot.rematch_active()
    }

    fn cancel_decision(&mut self) {
        self.pending_session = None;
        self.pending_decision = None;
        self.pending_is_preview = false;
        self.parallel_ctx = None;
    }

    fn prepare_decision(&mut self, battle: &mut Battle, dex: &Dex, legal: &[SearchChoice]) {
        if self.pending_session.is_some() || self.pending_decision.is_some() || legal.is_empty() {
            return;
        }
        let Ok(req) = self.sync_channel(battle, dex) else {
            return;
        };
        let legal_strings: Vec<String> = legal.iter().map(|c| c.to_input(dex)).collect();
        let is_preview = req
            .get("teamPreview")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || legal_strings
                .first()
                .is_some_and(|s| s.starts_with("team "));
        self.pending_is_preview = is_preview;
        if is_preview {
            self.bot.set_preview_budget_scaled(self.preview_iters);
        }
        match self
            .bot
            .begin_root_do_session(&req, &legal_strings, self.battle_iters)
        {
            Ok(sess) => {
                if is_preview && (sess.is_done() || sess.target_iterations() == 0) {
                    self.pending_session = Some(RefugePendingSession::Stage1Preview {
                        session: sess,
                        progress: 0,
                        target: self.preview_iters.max(1),
                    });
                } else {
                    self.pending_session = Some(RefugePendingSession::Active(sess));
                }
            }
            Err(_) => {
                self.pending_decision = Some(CastleBotDecision {
                    choice: legal_strings.first().cloned(),
                    iters: 0,
                    fallbacks: 1,
                    value: 0.5,
                    root_policy: None,
                    threads_stats: Default::default(),
                });
            }
        }
    }

    fn step_decision(&mut self, slice_iters: u32) -> CastleStepStatus {
        if let Some(ref dec) = self.pending_decision {
            let iters = if self.pending_is_preview && dec.iters == 0 {
                self.preview_iters.max(1)
            } else {
                dec.iters
            };
            return CastleStepStatus {
                done: true,
                iterations: iters,
                target: iters,
                is_preview: self.pending_is_preview,
            };
        }
        let Some(ref mut pending) = self.pending_session else {
            return CastleStepStatus {
                done: true,
                iterations: 0,
                target: 0,
                is_preview: self.pending_is_preview,
            };
        };
        match pending {
            RefugePendingSession::Stage1Preview {
                session,
                progress,
                target,
            } => {
                let target_val = *target;
                if slice_iters == 0 {
                    return CastleStepStatus {
                        done: false,
                        iterations: *progress,
                        target: target_val,
                        is_preview: true,
                    };
                }
                *progress = progress.saturating_add(slice_iters).min(target_val);
                if *progress < target_val {
                    return CastleStepStatus {
                        done: false,
                        iterations: *progress,
                        target: target_val,
                        is_preview: true,
                    };
                }
                let dec = session.step(u32::MAX).unwrap_or(CastleBotDecision {
                    choice: None,
                    iters: target_val,
                    fallbacks: 0,
                    value: 0.5,
                    root_policy: None,
                    threads_stats: Default::default(),
                });
                if let Some(ev) = session.take_preview_opp_ev() {
                    self.bot.set_preview_opp_ev(Some(ev));
                }
                self.last_value = dec.value;
                self.last_iters = dec.iters.max(target_val);
                self.pending_session = None;
                self.pending_decision = Some(dec);
                CastleStepStatus {
                    done: true,
                    iterations: target_val,
                    target: target_val,
                    is_preview: true,
                }
            }
            RefugePendingSession::Active(bsess) => {
                let target = bsess.target_iterations();
                let is_preview = bsess.is_preview();
                if slice_iters == 0 {
                    return CastleStepStatus {
                        done: false,
                        iterations: bsess.iterations_done(),
                        target,
                        is_preview,
                    };
                }
                if let Some(dec) = bsess.step(slice_iters) {
                    if let Some(ev) = bsess.take_preview_opp_ev() {
                        self.bot.set_preview_opp_ev(Some(ev));
                    }
                    let iters = dec.iters;
                    self.last_value = dec.value;
                    self.last_iters = iters;
                    self.pending_session = None;
                    self.pending_decision = Some(dec);
                    CastleStepStatus {
                        done: true,
                        iterations: iters,
                        target: target.max(iters),
                        is_preview,
                    }
                } else {
                    CastleStepStatus {
                        done: false,
                        iterations: bsess.iterations_done(),
                        target,
                        is_preview,
                    }
                }
            }
        }
    }

    fn choose(&mut self, battle: &mut Battle, dex: &Dex, legal: &[SearchChoice]) -> SearchChoice {
        self.prepare_decision(battle, dex, legal);
        while self.pending_decision.is_none() && self.pending_session.is_some() {
            let _ = self.step_decision(u32::MAX);
        }
        let chosen = self
            .pending_decision
            .take()
            .and_then(|d| {
                self.last_value = d.value;
                self.last_iters = d.iters;
                d.choice
            })
            .and_then(|s| find_choice(dex, legal, &s));
        self.pending_session = None;
        self.pending_is_preview = false;
        self.parallel_ctx = None;
        chosen.unwrap_or(legal[0])
    }

    fn finalize_active_session_if_done(&mut self) -> Option<CastleStepStatus> {
        let is_done = match self.pending_session.as_ref() {
            Some(RefugePendingSession::Active(bsess)) => bsess.is_done(),
            _ => false,
        };
        if !is_done {
            return None;
        }
        let Some(RefugePendingSession::Active(mut bsess)) = self.pending_session.take() else {
            return None;
        };
        let target = bsess.target_iterations();
        let is_preview = bsess.is_preview();
        let dec = bsess.finalize_if_done()?;
        if let Some(ev) = bsess.take_preview_opp_ev() {
            self.bot.set_preview_opp_ev(Some(ev));
        }
        let iters = dec.iters;
        self.last_value = dec.value;
        self.last_iters = iters;
        self.pending_decision = Some(dec);
        self.parallel_ctx = None;
        Some(CastleStepStatus {
            done: true,
            iterations: iters,
            target: target.max(iters),
            is_preview,
        })
    }

    fn parallel_prepare(
        &mut self,
        battle: &mut Battle,
        dex: &Dex,
        legal: &[SearchChoice],
        n_workers: usize,
    ) -> Value {
        self.prepare_decision(battle, dex, legal);
        if let Some(ref dec) = self.pending_decision {
            let iters = if self.pending_is_preview && dec.iters == 0 {
                self.preview_iters.max(1)
            } else {
                dec.iters
            };
            return json!({
                "kind": "done",
                "active": true,
                "done": true,
                "iterations": iters,
                "target": iters,
                "isPreview": self.pending_is_preview,
            });
        }
        if let Some(st) = self.finalize_active_session_if_done() {
            return json!({
                "kind": "done",
                "active": true,
                "done": true,
                "iterations": st.iterations,
                "target": st.target,
                "isPreview": st.is_preview,
            });
        }
        if let Some(ref ctx) = self.parallel_ctx {
            let (iters, target, is_preview) = match self.pending_session.as_ref() {
                Some(RefugePendingSession::Active(bsess)) => (
                    bsess.iterations_done(),
                    bsess.target_iterations(),
                    bsess.is_preview(),
                ),
                _ => (0, 0, self.pending_is_preview),
            };
            return match ctx.kind {
                ParallelKind::Preview => json!({
                    "kind": "preview",
                    "alreadyInitialized": true,
                    "active": true,
                    "done": false,
                    "iterations": iters,
                    "target": target,
                    "isPreview": is_preview,
                }),
                ParallelKind::Battle => json!({
                    "kind": "battle",
                    "alreadyInitialized": true,
                    "plans": ctx.battle_plans,
                    "active": true,
                    "done": false,
                    "iterations": iters,
                    "target": target,
                    "isPreview": is_preview,
                }),
            };
        }
        let n_w = n_workers.clamp(1, 32);
        let Some(RefugePendingSession::Active(ref mut bsess)) = self.pending_session else {
            return json!({
                "kind": "serial",
                "active": self.pending_session.is_some(),
                "done": false,
                "iterations": 0,
                "target": 0,
                "isPreview": self.pending_is_preview,
            });
        };
        let iters = bsess.iterations_done();
        let target = bsess.target_iterations();
        if let Some(psess) = bsess.preview_session_mut() {
            let init_bytes = psess.export_parallel_init();
            self.parallel_ctx = Some(ParallelDispatchCtx {
                kind: ParallelKind::Preview,
                init_bytes,
                battle_plans: Vec::new(),
                pending_battle_cmd: None,
            });
            return json!({
                "kind": "preview",
                "alreadyInitialized": false,
                "active": true,
                "done": false,
                "iterations": iters,
                "target": target,
                "isPreview": true,
            });
        }
        if let Some(isess) = bsess.battle_session_mut() {
            if let Some((init_bytes, plans)) = isess.export_parallel_init(n_w) {
                let plans_json = json!(plans);
                self.parallel_ctx = Some(ParallelDispatchCtx {
                    kind: ParallelKind::Battle,
                    init_bytes,
                    battle_plans: plans,
                    pending_battle_cmd: None,
                });
                return json!({
                    "kind": "battle",
                    "alreadyInitialized": false,
                    "plans": plans_json,
                    "active": true,
                    "done": false,
                    "iterations": iters,
                    "target": target,
                    "isPreview": false,
                });
            }
        }
        json!({
            "kind": "serial",
            "active": true,
            "done": false,
            "iterations": iters,
            "target": target,
            "isPreview": bsess.is_preview(),
        })
    }

    fn parallel_init_bytes(&self) -> Vec<u8> {
        self.parallel_ctx
            .as_ref()
            .map(|c| c.init_bytes.clone())
            .unwrap_or_default()
    }

    fn parallel_next_step(&mut self, max_sims: u32) -> Value {
        if let Some(ref dec) = self.pending_decision {
            return json!({
                "done": true,
                "active": true,
                "iterations": dec.iters,
                "target": dec.iters,
                "isPreview": self.pending_is_preview,
            });
        }
        let Some(kind) = self.parallel_ctx.as_ref().map(|c| c.kind) else {
            return json!({
                "done": true,
                "active": false,
                "iterations": 0,
                "target": 0,
                "isPreview": self.pending_is_preview,
            });
        };
        match kind {
            ParallelKind::Preview => {
                let batch_opt = {
                    let Some(RefugePendingSession::Active(ref mut bsess)) = self.pending_session
                    else {
                        return json!({ "done": true, "active": false, "iterations": 0, "target": 0, "isPreview": true });
                    };
                    let Some(psess) = bsess.preview_session_mut() else {
                        return json!({ "done": true, "active": false, "iterations": 0, "target": 0, "isPreview": true });
                    };
                    let cap = if max_sims == 0 { u32::MAX } else { max_sims };
                    let batch = psess.next_parallel_batch(cap);
                    let iters = bsess.iterations_done();
                    let target = bsess.target_iterations();
                    (batch, iters, target)
                };
                match batch_opt.0 {
                    Some(tasks) => json!({
                        "done": false,
                        "kind": "preview",
                        "tasks": tasks,
                        "active": true,
                        "iterations": batch_opt.1,
                        "target": batch_opt.2,
                        "isPreview": true,
                    }),
                    None => {
                        let st = self.finalize_active_session_if_done();
                        let (iters, target) = st
                            .map(|s| (s.iterations, s.target))
                            .unwrap_or((batch_opt.1, batch_opt.2));
                        json!({
                            "done": true,
                            "kind": "preview",
                            "active": true,
                            "iterations": iters,
                            "target": target,
                            "isPreview": true,
                        })
                    }
                }
            }
            ParallelKind::Battle => {
                let plans = self
                    .parallel_ctx
                    .as_ref()
                    .map(|c| c.battle_plans.clone())
                    .unwrap_or_default();
                let n_w = plans.len().max(1) as u32;
                let (coupled_cap, uncoupled_cap) = if max_sims == 0 {
                    ((2_048u32.saturating_mul(n_w)).clamp(4_096, 24_576), u32::MAX)
                } else {
                    (max_sims.clamp(1_024, 24_576), max_sims.clamp(2_048, 65_536))
                };
                let wave_opt = {
                    let Some(RefugePendingSession::Active(ref mut bsess)) = self.pending_session
                    else {
                        return json!({ "done": true, "active": false, "iterations": 0, "target": 0, "isPreview": false });
                    };
                    let Some(isess) = bsess.battle_session_mut() else {
                        return json!({ "done": true, "active": false, "iterations": 0, "target": 0, "isPreview": false });
                    };
                    let wave = isess.next_parallel_wave(&plans, coupled_cap, uncoupled_cap);
                    let iters = bsess.iterations_done();
                    let target = bsess.target_iterations();
                    (wave, iters, target)
                };
                match wave_opt.0 {
                    Some((cmd, cmds)) => {
                        if let Some(ref mut ctx) = self.parallel_ctx {
                            ctx.pending_battle_cmd = Some(cmd);
                        }
                        json!({
                            "done": false,
                            "kind": "battle",
                            "cmds": cmds,
                            "active": true,
                            "iterations": wave_opt.1,
                            "target": wave_opt.2,
                            "isPreview": false,
                        })
                    }
                    None => {
                        let st = self.finalize_active_session_if_done();
                        let (iters, target) = st
                            .map(|s| (s.iterations, s.target))
                            .unwrap_or((wave_opt.1, wave_opt.2));
                        json!({
                            "done": true,
                            "kind": "battle",
                            "active": true,
                            "iterations": iters,
                            "target": target,
                            "isPreview": false,
                        })
                    }
                }
            }
        }
    }

    fn parallel_ingest_step(&mut self, results_json: &str) -> Result<Value, String> {
        let Some(kind) = self.parallel_ctx.as_ref().map(|c| c.kind) else {
            return Ok(json!({
                "active": false,
                "done": true,
                "iterations": self.last_iters,
                "target": self.last_iters,
                "isPreview": self.pending_is_preview,
            }));
        };
        match kind {
            ParallelKind::Preview => {
                let results: Vec<PreviewCellResult> = serde_json::from_str(results_json)
                    .map_err(|e| format!("preview results json: {e}"))?;
                let (done, iters, target) = {
                    let Some(RefugePendingSession::Active(ref mut bsess)) = self.pending_session
                    else {
                        return Ok(json!({ "active": false, "done": true, "iterations": 0, "target": 0, "isPreview": true }));
                    };
                    let Some(psess) = bsess.preview_session_mut() else {
                        return Ok(json!({ "active": false, "done": true, "iterations": 0, "target": 0, "isPreview": true }));
                    };
                    let done = psess.ingest_parallel_batch(&results);
                    (done, bsess.iterations_done(), bsess.target_iterations())
                };
                if done {
                    if let Some(st) = self.finalize_active_session_if_done() {
                        return Ok(json!({
                            "active": true,
                            "done": true,
                            "iterations": st.iterations,
                            "target": st.target,
                            "isPreview": true,
                        }));
                    }
                }
                Ok(json!({
                    "active": true,
                    "done": done,
                    "iterations": iters,
                    "target": target,
                    "isPreview": true,
                }))
            }
            ParallelKind::Battle => {
                let outs: Vec<ShardWaveExecOut> = serde_json::from_str(results_json)
                    .map_err(|e| format!("battle wave outputs json: {e}"))?;
                let cmd = self
                    .parallel_ctx
                    .as_mut()
                    .and_then(|c| c.pending_battle_cmd.take())
                    .ok_or_else(|| "no pending battle wave command".to_string())?;
                let (done, iters, target) = {
                    let Some(RefugePendingSession::Active(ref mut bsess)) = self.pending_session
                    else {
                        return Ok(json!({ "active": false, "done": true, "iterations": 0, "target": 0, "isPreview": false }));
                    };
                    let Some(isess) = bsess.battle_session_mut() else {
                        return Ok(json!({ "active": false, "done": true, "iterations": 0, "target": 0, "isPreview": false }));
                    };
                    isess.ingest_parallel_wave(&cmd, &outs);
                    (bsess.is_done(), bsess.iterations_done(), bsess.target_iterations())
                };
                if done {
                    if let Some(st) = self.finalize_active_session_if_done() {
                        return Ok(json!({
                            "active": true,
                            "done": true,
                            "iterations": st.iterations,
                            "target": st.target,
                            "isPreview": false,
                        }));
                    }
                }
                Ok(json!({
                    "active": true,
                    "done": done,
                    "iterations": iters,
                    "target": target,
                    "isPreview": false,
                }))
            }
        }
    }

    fn last_decision_value(&self) -> f64 {
        self.last_value
    }

    fn last_decision_iterations(&self) -> u32 {
        self.last_iters
    }
}

/// Core match controller (shared by WASM export and native Rust unit tests).
pub struct RefugeCore {
    bot_name: String,
    player_name: String,
    custom_bot_team: bool,
    bot_sets: Vec<PokemonSet>,
    player_sets: Vec<PokemonSet>,
    player_item_ids: Vec<String>,
    battle: Battle,
    bot_agent: Gen2CastleRefugeAgent,
    renderer: CastleLogRenderer,
    turn_logs: Vec<String>,
    last_turn_html: String,
    option_map: HashMap<String, SearchChoice>,
}

impl RefugeCore {
    pub fn new(
        bot_name: String,
        player_name: String,
        player_mons: Vec<JsMonSpec>,
        seed: u64,
        battle_iters: u32,
        preview_iters: u32,
    ) -> Result<Self, String> {
        Self::new_with_bot_selection(
            bot_name,
            player_name,
            player_mons,
            None,
            None,
            seed,
            battle_iters,
            preview_iters,
        )
    }

    pub fn new_with_bot_selection(
        bot_name: String,
        player_name: String,
        player_mons: Vec<JsMonSpec>,
        bot_mons: Option<Vec<JsMonSpec>>,
        bot_team_id: Option<String>,
        seed: u64,
        battle_iters: u32,
        preview_iters: u32,
    ) -> Result<Self, String> {
        let a = assets();
        let (player_sets, player_ppups, player_item_ids) =
            build_js_party_sets(a, &player_mons, "パーティ")?;

        let mut rng = SplitMix64::new(seed ^ 0x9e3779b97f4a7c15);
        let (custom_bot_team, bot_sets, bot_ppups) = if let Some(ref bmons) = bot_mons {
            let (sets, ppups, _item_ids) = build_js_party_sets(a, bmons, "相手パーティ")?;
            (true, sets, Some(ppups))
        } else if let Some(ref tid) = bot_team_id {
            if let Some(found) = a.team_pool.iter().find(|t| t.id == *tid) {
                (true, found.sets.clone(), None)
            } else {
                let cluster_matches: Vec<RawPoolTeam> = a
                    .team_pool
                    .iter()
                    .filter(|t| t.cluster_key() == tid.as_str())
                    .cloned()
                    .collect();
                if !cluster_matches.is_empty() {
                    let (_drawn_id, sets) = draw_bot_team(&cluster_matches, &mut rng)?;
                    (true, sets, None)
                } else {
                    return Err(format!("指定された相手パーティが見つかりません: {tid}"));
                }
            }
        } else {
            let (_bot_team_id, sets) = draw_bot_team(&a.team_pool, &mut rng)?;
            (false, sets, None)
        };
        let seed_str = rng.battle_seed();

        let mut battle = Battle::from_fixture_with_ruleset(
            &a.dex,
            &seed_str,
            &bot_sets,
            &player_sets,
            Ruleset::castle_free(),
        )
        .map_err(|e| format!("対戦の初期化に失敗しました: {e:?}"))?;

        // Apply configured PP Ups (0..=3) consistently with PD0 / Castle PBS.
        if let Some(ref ppups) = bot_ppups {
            apply_side_ppups(&a.dex, &mut battle, 0, ppups);
        }
        apply_side_ppups(&a.dex, &mut battle, 1, &player_ppups);

        let use_adaptive = battle_iters == 0;
        let effective_battle_iters = if battle_iters == 0 {
            a.prod_battle_adaptive_cap
        } else {
            battle_iters.max(200)
        };
        let effective_preview_iters = if preview_iters == 0 {
            a.prod_preview_iters
        } else {
            preview_iters.max(200)
        };
        let mut bot_agent = Gen2CastleRefugeAgent::new(
            0,
            &bot_sets,
            &a.castle_pool,
            rng.next(),
            effective_battle_iters,
            effective_preview_iters,
            use_adaptive,
        );
        // Prime initial Team Preview `|poke|` lines so `set_rematch_history` can match immediately.
        let _ = bot_agent.sync_channel(&mut battle, &a.dex);

        let renderer = CastleLogRenderer::new(bot_name.clone(), player_name.clone());

        Ok(Self {
            bot_name,
            player_name,
            custom_bot_team,
            bot_sets,
            player_sets,
            player_item_ids,
            battle,
            bot_agent,
            renderer,
            turn_logs: Vec::new(),
            last_turn_html: String::new(),
            option_map: HashMap::new(),
        })
    }

    pub fn bot_roster_json(&self) -> Value {
        let a = assets();
        Value::Array(
            self.battle.sides[0]
                .roster
                .iter()
                .enumerate()
                .map(|(i, mon)| {
                    let has_item = self
                        .bot_sets
                        .get(i)
                        .map(|s| !s.item.is_empty())
                        .unwrap_or(mon.item.is_some());
                    json!({
                        "speciesId": a.dex.species.key(mon.species),
                        "level": mon.level,
                        "gender": gender_jp(mon.gender),
                        "hasItem": has_item,
                    })
                })
                .collect(),
        )
    }

    /// The browser supplies only its most recent log per public roster.
    /// Let the same observer as Castle select the prior before any pondering.
    pub fn set_rematch_history(&mut self, history: &[Vec<String>]) -> bool {
        let _ = self.bot_agent.sync_channel(&mut self.battle, &assets().dex);
        self.bot_agent.set_rematch_history(history)
    }

    pub fn set_rematch_protocol_lines(&mut self, lines: &[String]) -> bool {
        let _ = self.bot_agent.sync_channel(&mut self.battle, &assets().dex);
        self.bot_agent.set_rematch_protocol_lines(lines)
    }

    pub fn export_protocol_log(&self) -> Vec<String> {
        export_p1_protocol_lines(&self.battle.log)
    }

    pub fn turn_logs(&self) -> &[String] {
        &self.turn_logs
    }

    pub fn rematch_active(&self) -> bool {
        self.bot_agent.rematch_active()
    }

    /// Incrementally advance background pondering for the bot's current decision point
    /// by up to `budget` search iterations (0-ULP identical to synchronous `choose`).
    pub fn ponder_step(&mut self, budget: u32) -> Value {
        let a = assets();
        if self.battle.outcome().is_some() {
            self.bot_agent.cancel_decision();
            return json!({
                "active": false,
                "done": true,
                "iterations": 0,
                "target": 0,
                "isPreview": false,
            });
        }
        let bot_choices = self.battle.legal_choices(&a.dex, 0);
        if bot_choices.is_empty() {
            self.bot_agent.cancel_decision();
            return json!({
                "active": false,
                "done": true,
                "iterations": 0,
                "target": 0,
                "isPreview": false,
            });
        }
        self.bot_agent
            .prepare_decision(&mut self.battle, &a.dex, &bot_choices);
        let st = self.bot_agent.step_decision(budget);
        json!({
            "active": true,
            "done": st.done,
            "iterations": st.iterations,
            "target": st.target,
            "isPreview": st.is_preview,
        })
    }

    pub fn parallel_prepare(&mut self, n_workers: u32) -> Value {
        let a = assets();
        if self.battle.outcome().is_some() {
            self.bot_agent.cancel_decision();
            return json!({
                "kind": "none",
                "active": false,
                "done": true,
                "iterations": 0,
                "target": 0,
                "isPreview": false,
            });
        }
        let bot_choices = self.battle.legal_choices(&a.dex, 0);
        if bot_choices.is_empty() {
            self.bot_agent.cancel_decision();
            return json!({
                "kind": "none",
                "active": false,
                "done": true,
                "iterations": 0,
                "target": 0,
                "isPreview": false,
            });
        }
        self.bot_agent
            .parallel_prepare(&mut self.battle, &a.dex, &bot_choices, n_workers as usize)
    }

    pub fn parallel_init_bytes(&self) -> Vec<u8> {
        self.bot_agent.parallel_init_bytes()
    }

    pub fn parallel_next_step(&mut self, max_sims: u32) -> Value {
        self.bot_agent.parallel_next_step(max_sims)
    }

    pub fn parallel_ingest_step(&mut self, results_json: &str) -> Result<Value, String> {
        self.bot_agent.parallel_ingest_step(results_json)
    }

    pub fn select_teams(&mut self, p1_1based: u8, p2_1based: u8, p3_1based: u8) -> Result<Value, String> {
        self.select_teams_inner(p1_1based, p2_1based, p3_1based, true)
    }

    fn select_teams_inner(
        &mut self,
        p1_1based: u8,
        p2_1based: u8,
        p3_1based: u8,
        include_turn_logs: bool,
    ) -> Result<Value, String> {
        let a = assets();
        if self.battle.outcome().is_some()
            || self.battle.sides[1].request_state() != Some(RequestKind::TeamPreview)
        {
            return Err("現在はポケモン選択画面ではありません。".into());
        }

        let party_len = self.battle.sides[1].party.len();
        let picks = [p1_1based, p2_1based, p3_1based];
        for (i, &slot_1based) in picks.iter().enumerate() {
            if slot_1based == 0 || (slot_1based as usize) > party_len {
                return Err(format!("不正な選出番号です: {slot_1based}"));
            }
            if picks[..i].contains(&slot_1based) {
                return Err("同じポケモンが重複して選ばれています。".into());
            }
        }
        let total_lv: u32 = picks
            .iter()
            .filter_map(|&p| {
                let r_slot = *self.battle.sides[1].party.get((p - 1) as usize)? as usize;
                self.battle.sides[1].roster.get(r_slot).map(|m| m.level as u32)
            })
            .sum();
        if total_lv > MAX_TOTAL_LEVEL_CAP {
            return Err(format!(
                "選出した3匹のレベル合計が {total_lv} です（{MAX_TOTAL_LEVEL_CAP}以下にしてください）。"
            ));
        }

        let bot_choices = self.battle.legal_choices(&a.dex, 0);
        if bot_choices.is_empty() {
            return Err("AI側の選出候補がありません。".into());
        }
        let bot_pick = self.bot_agent.choose(&mut self.battle, &a.dex, &bot_choices);
        let player_pick = SearchChoice::Team(picks);

        self.battle
            .apply_choices(&a.dex, [Some(bot_pick), Some(player_pick)])
            .map_err(|e| format!("選出の確定に失敗しました: {e:?}"))?;

        let html = self.renderer.consume_new_lines(&self.battle.log, &a.dex, &a.i18n);
        self.last_turn_html = html.clone();
        self.turn_logs.clear();
        if !html.is_empty() {
            self.turn_logs.push(html);
        }

        Ok(self.snapshot_json_with_logs(include_turn_logs))
    }

    pub fn submit_option(&mut self, option_value: &str) -> Result<Value, String> {
        self.submit_option_inner(option_value, true)
    }

    fn submit_option_inner(
        &mut self,
        option_value: &str,
        include_turn_logs: bool,
    ) -> Result<Value, String> {
        let a = assets();
        if self.battle.outcome().is_some() {
            return Err("この対戦は既に終了しています。".into());
        }
        // Refresh legal choice map if needed.
        if self.option_map.is_empty() {
            let _ = self.build_player_options();
        }
        let player_choice = *self
            .option_map
            .get(option_value)
            .ok_or_else(|| format!("選択できない行動です: {option_value}"))?;

        let p_legal = self.battle.legal_choices(&a.dex, 1);
        if !p_legal.contains(&player_choice) {
            return Err(format!("現在選択できない行動です: {option_value}"));
        }

        let was_forced_switch =
            self.battle.sides[1].request_state() == Some(RequestKind::Switch);

        let bot_choices = self.battle.legal_choices(&a.dex, 0);
        let bot_pick = if bot_choices.is_empty() {
            None
        } else {
            Some(self.bot_agent.choose(&mut self.battle, &a.dex, &bot_choices))
        };

        self.battle
            .apply_choices(&a.dex, [bot_pick, Some(player_choice)])
            .map_err(|e| format!("ターンの進行に失敗しました: {e:?}"))?;

        // Auto-resolve any bot-only forced switches so player always lands on an actionable state or end.
        let mut guard = 0u32;
        while self.battle.outcome().is_none() && guard < 16 {
            let p_choices = self.battle.legal_choices(&a.dex, 1);
            if !p_choices.is_empty() {
                break;
            }
            let b_choices = self.battle.legal_choices(&a.dex, 0);
            if b_choices.is_empty() {
                break;
            }
            let b_pick = self.bot_agent.choose(&mut self.battle, &a.dex, &b_choices);
            self.battle
                .apply_choices(&a.dex, [Some(b_pick), None])
                .map_err(|e| format!("相手の交代処理に失敗しました: {e:?}"))?;
            guard += 1;
        }

        let html = self.renderer.consume_new_lines(&self.battle.log, &a.dex, &a.i18n);
        self.last_turn_html = html.clone();
        if !html.is_empty() {
            if was_forced_switch {
                if let Some(last) = self.turn_logs.last_mut() {
                    if !last.is_empty() {
                        last.push('\n');
                    }
                    last.push_str(&html);
                } else {
                    self.turn_logs.push(html);
                }
            } else {
                self.turn_logs.push(html);
            }
        }

        Ok(self.snapshot_json_with_logs(include_turn_logs))
    }

    fn build_player_options(&mut self) -> Vec<Value> {
        let a = assets();
        self.option_map.clear();
        let legal = self.battle.legal_choices(&a.dex, 1);
        if legal.is_empty() {
            return Vec::new();
        }

        let req = self.battle.sides[1].request_state();
        let mut opts = Vec::new();

        if req == Some(RequestKind::Switch) {
            for &ch in &legal {
                if let SearchChoice::Switch(pos) = ch {
                    let idx = (pos as usize).saturating_sub(1);
                    if let Some(&slot) = self.battle.sides[1].party.get(idx) {
                        if let Some(mon) = self.battle.sides[1].roster.get(slot as usize) {
                            let sp = jp_species(&a.i18n, &a.dex, a.dex.species.key(mon.species));
                            let st = if mon.status != Status::None && !mon.fainted {
                                "●"
                            } else {
                                "　"
                            };
                            let val = format!("C{pos}");
                            let label =
                                format!("{}[{}/{}]{st}", pad_castle(&sp, 12), mon.hp, mon.maxhp);
                            self.option_map.insert(val.clone(), ch);
                            opts.push(json!({ "value": val, "label": label, "disabled": false }));
                        }
                    }
                }
            }
            return opts;
        }

        let Some(active_slot) = self.battle.sides[1].active.map(|s| s as usize) else {
            return Vec::new();
        };
        let Some(active_mon) = self.battle.sides[1].roster.get(active_slot) else {
            return Vec::new();
        };

        let mut legal_moves: HashMap<MoveId, SearchChoice> = HashMap::new();
        let mut has_pass = false;
        for &ch in &legal {
            match ch {
                SearchChoice::Move(mid) => {
                    legal_moves.insert(mid, ch);
                }
                SearchChoice::Pass => {
                    has_pass = true;
                }
                _ => {}
            }
        }

        // If Struggle is forced when learned Struggle has 0 PP, show it as automatic `A`
        // rather than matching the exhausted slot.
        let mut matched_any_slot = false;
        for (i, slot) in active_mon.move_slots.iter().enumerate() {
            let mv_key = a.dex.moves.key(slot.id);
            let mv_jp = jp_move(&a.i18n, &a.dex, mv_key);
            let val = format!("W{}", i + 1);
            let label = format!("{} [{}]", pad_castle(&mv_jp, 16), slot.pp);
            let exhausted_struggle = mv_key == "struggle" && slot.pp == 0;
            if !exhausted_struggle {
                if let Some(&ch) = legal_moves.get(&slot.id) {
                    matched_any_slot = true;
                    self.option_map.insert(val.clone(), ch);
                    opts.push(json!({ "value": val, "label": label, "disabled": false }));
                    continue;
                }
            }
            opts.push(json!({ "value": val, "label": label, "disabled": true }));
        }

        // Locked / recharge / Struggle / Pass fallback (`Value="A"` like Castle).
        if !matched_any_slot {
            if let Some((&mid, &ch)) = legal_moves.iter().next() {
                let mv_jp = jp_move(&a.i18n, &a.dex, a.dex.moves.key(mid));
                self.option_map.insert("A".to_string(), ch);
                opts.insert(
                    0,
                    json!({ "value": "A", "label": format!("{mv_jp} (自動)"), "disabled": false }),
                );
            } else if has_pass {
                self.option_map.insert("A".to_string(), SearchChoice::Pass);
                opts.insert(
                    0,
                    json!({ "value": "A", "label": "待機 (自動)", "disabled": false }),
                );
            }
        }

        for &ch in &legal {
            if let SearchChoice::Switch(pos) = ch {
                let idx = (pos as usize).saturating_sub(1);
                if let Some(&slot) = self.battle.sides[1].party.get(idx) {
                    if let Some(mon) = self.battle.sides[1].roster.get(slot as usize) {
                        let sp = jp_species(&a.i18n, &a.dex, a.dex.species.key(mon.species));
                        let st = if mon.status != Status::None && !mon.fainted {
                            "●"
                        } else {
                            ""
                        };
                        let val = format!("C{pos}");
                        let label =
                            format!("{}[{}/{}]{st}", pad_castle(&sp, 10), mon.hp, mon.maxhp);
                        self.option_map.insert(val.clone(), ch);
                        opts.push(json!({ "value": val, "label": label, "disabled": false }));
                    }
                }
            }
        }

        opts
    }

    pub fn snapshot_json(&mut self) -> Value {
        self.snapshot_json_with_logs(true)
    }

    fn snapshot_json_with_logs(&mut self, include_turn_logs: bool) -> Value {
        let a = assets();
        let outcome = self.battle.outcome();
        let (phase, winner) = if let Some(o) = outcome {
            let w = match o {
                Outcome::P1Win => "BOT",
                Outcome::P2Win => "PLAYER",
                Outcome::Tie => "DRAW",
            };
            ("FINISHED", Some(w))
        } else {
            match self.battle.sides[1].request_state() {
                Some(RequestKind::TeamPreview) => ("PREVIEW", None),
                Some(RequestKind::Switch) => ("CHANGE", None),
                Some(RequestKind::Move) => ("INPUT", None),
                _ => ("ERROR", None),
            }
        };

        let options = if phase == "INPUT" || phase == "CHANGE" {
            self.build_player_options()
        } else {
            Vec::new()
        };

        let effective_phase = if (phase == "INPUT" || phase == "CHANGE") && options.is_empty() {
            "ERROR"
        } else {
            phase
        };

        let active_view = |side: usize| -> Value {
            let Some(slot) = self.battle.sides[side].active else {
                return Value::Null;
            };
            let Some(mon) = self.battle.sides[side].roster.get(slot as usize) else {
                return Value::Null;
            };
            json!({
                "jp": jp_species(&a.i18n, &a.dex, a.dex.species.key(mon.species)),
                "gender": gender_jp(mon.gender),
                "level": mon.level,
                "hp": mon.hp,
                "maxHp": mon.maxhp,
                "status": if mon.fainted { "fnt" } else { mon.status.as_str() },
            })
        };

        let mail_item_id = a.dex.items.id("mail");
        let player_team: Vec<Value> = self.battle.sides[1]
            .party
            .iter()
            .filter_map(|&slot| {
                let mon = self.battle.sides[1].roster.get(slot as usize)?;
                let moves: Vec<Value> = mon
                    .move_slots
                    .iter()
                    .map(|ms| {
                        let key = a.dex.moves.key(ms.id);
                        json!({
                            "id": key,
                            "jp": jp_move(&a.i18n, &a.dex, key),
                            "pp": ms.pp,
                            "maxPp": ms.maxpp,
                        })
                    })
                    .collect();
                let item_jp = match mon.item {
                    Some(iid) if Some(iid) == mail_item_id => {
                        let orig = self
                            .player_item_ids
                            .get(slot as usize)
                            .map(|s| s.as_str())
                            .unwrap_or("mail");
                        if orig.is_empty() {
                            jp_item(&a.i18n, &a.dex, "mail")
                        } else {
                            jp_item(&a.i18n, &a.dex, orig)
                        }
                    }
                    Some(iid) => jp_item(&a.i18n, &a.dex, a.dex.items.key(iid)),
                    None => String::new(),
                };
                Some(json!({
                    "jp": jp_species(&a.i18n, &a.dex, a.dex.species.key(mon.species)),
                    "gender": gender_jp(mon.gender),
                    "level": mon.level,
                    "hp": mon.hp,
                    "maxHp": mon.maxhp,
                    "status": if mon.fainted { "fnt" } else { mon.status.as_str() },
                    "itemJp": item_jp,
                    "moves": moves,
                }))
            })
            .collect();

        let bot_remaining = self.battle.sides[0]
            .party
            .iter()
            .filter(|&&slot| {
                self.battle.sides[0]
                    .roster
                    .get(slot as usize)
                    .is_some_and(|m| !m.fainted && m.hp > 0)
            })
            .count();

        // Castle displays TURN-0 right after leads come out (`battle.turn == 1`),
        // TURN-1 after Turn 1 finishes (`battle.turn == 2`), etc.
        let display_turn = if effective_phase == "PREVIEW" {
            0
        } else {
            self.battle.turn.saturating_sub(1)
        };

        let player_roster: Vec<Value> = self
            .player_sets
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let ov = self.player_item_ids.get(i).map(|id| id.as_str());
                pokemon_set_to_js_roster(s, ov)
            })
            .collect();

        let mut obj = json!({
            "schemaVersion": REFUGE_SCHEMA_VERSION,
            "engine": "wasm-castle-free",
            "policyEpoch": nc2000_bot::compiled_preview::POLICY_EPOCH,
            "rematchActive": self.rematch_active(),
            "customBotTeam": self.custom_bot_team,
            "botName": self.bot_name,
            "playerName": self.player_name,
            "turn": display_turn,
            "phase": effective_phase,
            "winner": winner,
            "botActive": active_view(0),
            "playerActive": active_view(1),
            "botRemaining": bot_remaining,
            "playerTeam": player_team,
            "botRoster": self.bot_roster_json(),
            "playerRoster": player_roster,
            "options": options,
            "lastTurnHtml": self.last_turn_html,
            "turnLogCount": self.turn_logs.len(),
            "statusJp": {
                "": "　",
                "slp": "ねむり",
                "par": "まひ",
                "psn": "どく",
                "tox": "猛毒",
                "brn": "やけど",
                "frz": "こおり",
                "fnt": "ひんし"
            }
        });
        if include_turn_logs {
            obj["turnLogs"] = json!(self.turn_logs);
        }
        obj
    }
}

/// Browser WASM entry point exposed via `wasm-bindgen`.
#[wasm_bindgen]
pub struct RefugeSession {
    core: RefugeCore,
}

#[wasm_bindgen]
impl RefugeSession {
    #[wasm_bindgen(constructor)]
    pub fn new(
        bot_name: String,
        player_name: String,
        player_mons_json: String,
        seed_lo: u32,
        seed_hi: u32,
        battle_iters: u32,
        preview_iters: u32,
        bot_mons_json: Option<String>,
        bot_team_id: Option<String>,
    ) -> Result<RefugeSession, JsValue> {
        let player_mons: Vec<JsMonSpec> = serde_json::from_str(&player_mons_json)
            .map_err(|e| JsValue::from_str(&format!("パーティデータの形式が不正です: {e}")))?;
        let bot_mons: Option<Vec<JsMonSpec>> = match bot_mons_json {
            Some(ref raw) if !raw.trim().is_empty() => Some(
                serde_json::from_str(raw).map_err(|e| {
                    JsValue::from_str(&format!("相手パーティデータの形式が不正です: {e}"))
                })?,
            ),
            _ => None,
        };
        let bot_team_id = bot_team_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);
        let core = RefugeCore::new_with_bot_selection(
            bot_name,
            player_name,
            player_mons,
            bot_mons,
            bot_team_id,
            seed,
            battle_iters,
            preview_iters,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        Ok(RefugeSession { core })
    }

    pub fn snapshot(&mut self) -> String {
        self.core.snapshot_json_with_logs(false).to_string()
    }

    pub fn select_teams(&mut self, p1: u8, p2: u8, p3: u8) -> Result<String, JsValue> {
        self.core
            .select_teams_inner(p1, p2, p3, false)
            .map(|v| v.to_string())
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn submit_option(&mut self, option_value: String) -> Result<String, JsValue> {
        self.core
            .submit_option_inner(&option_value, false)
            .map(|v| v.to_string())
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn get_turn_logs(&self) -> String {
        serde_json::to_string(self.core.turn_logs()).unwrap_or_else(|_| "[]".into())
    }

    pub fn set_rematch_history(&mut self, history_json: String) -> bool {
        let Ok(history) = serde_json::from_str::<Vec<Vec<String>>>(&history_json) else {
            return false;
        };
        self.core.set_rematch_history(&history)
    }

    pub fn set_rematch_log(&mut self, prev_log_json: String) -> bool {
        let Ok(lines) = serde_json::from_str::<Vec<String>>(&prev_log_json) else {
            return false;
        };
        self.core.set_rematch_protocol_lines(&lines)
    }

    pub fn export_protocol_log(&self) -> String {
        serde_json::to_string(&self.core.export_protocol_log()).unwrap_or_else(|_| "[]".into())
    }

    pub fn ponder_step(&mut self, budget: u32) -> String {
        self.core.ponder_step(budget).to_string()
    }

    pub fn parallel_prepare(&mut self, n_workers: u32) -> String {
        self.core.parallel_prepare(n_workers).to_string()
    }

    pub fn parallel_init_bytes(&self) -> Vec<u8> {
        self.core.parallel_init_bytes()
    }

    pub fn parallel_next_step(&mut self, max_sims: u32) -> String {
        self.core.parallel_next_step(max_sims).to_string()
    }

    pub fn parallel_ingest_step(&mut self, results_json: String) -> Result<String, JsValue> {
        self.core
            .parallel_ingest_step(&results_json)
            .map(|v| v.to_string())
            .map_err(|e| JsValue::from_str(&e))
    }
}

/// Lightweight warmup for multi-worker WASM search helpers (`search-worker.js`):
/// initializes only the 38 KB `V9_G` / `CfV8` weights without parsing DEX/learnsets/team pools.
#[wasm_bindgen]
pub fn warmup_search_worker() -> String {
    let _ = get_global_vnet_arc();
    json!({
        "ok": true,
        "schemaVersion": REFUGE_SCHEMA_VERSION,
    })
    .to_string()
}

/// Stateful per-worker WASM search executor for multi-worker Preview & `SteppedRootDo` Battle.
#[wasm_bindgen]
pub struct WasmSearchWorker {
    preview: Option<PreviewCellWorker>,
    battle: Option<BattleShardWorker>,
}

#[wasm_bindgen]
impl WasmSearchWorker {
    #[wasm_bindgen(constructor)]
    pub fn new() -> WasmSearchWorker {
        let _ = get_global_vnet_arc();
        WasmSearchWorker {
            preview: None,
            battle: None,
        }
    }

    pub fn init_preview(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        self.battle = None;
        let w = PreviewCellWorker::from_init_bytes(bytes).map_err(|e| JsValue::from_str(&e))?;
        self.preview = Some(w);
        Ok(())
    }

    pub fn run_preview_batch(&self, tasks_json: &str) -> Result<String, JsValue> {
        let w = self
            .preview
            .as_ref()
            .ok_or_else(|| JsValue::from_str("preview worker not initialized"))?;
        let tasks: Vec<PreviewCellTask> = serde_json::from_str(tasks_json)
            .map_err(|e| JsValue::from_str(&format!("preview tasks json: {e}")))?;
        let out = w.eval_batch(&tasks);
        serde_json::to_string(&out)
            .map_err(|e| JsValue::from_str(&format!("preview results serialize: {e}")))
    }

    pub fn init_battle(&mut self, bytes: &[u8], plan_json: &str) -> Result<(), JsValue> {
        self.preview = None;
        let plan: WorldShardPlan = serde_json::from_str(plan_json)
            .map_err(|e| JsValue::from_str(&format!("battle shard plan json: {e}")))?;
        let w = BattleShardWorker::from_init_bytes(bytes, plan)
            .map_err(|e| JsValue::from_str(&e))?;
        self.battle = Some(w);
        Ok(())
    }

    pub fn run_battle_wave(&mut self, cmd_json: &str) -> Result<String, JsValue> {
        let w = self
            .battle
            .as_mut()
            .ok_or_else(|| JsValue::from_str("battle worker not initialized"))?;
        let cmd: ShardWaveExecCmd = serde_json::from_str(cmd_json)
            .map_err(|e| JsValue::from_str(&format!("battle wave cmd json: {e}")))?;
        let out = w.run_wave(&cmd);
        serde_json::to_string(&out)
            .map_err(|e| JsValue::from_str(&format!("battle wave out serialize: {e}")))
    }

    pub fn clear(&mut self) {
        self.preview = None;
        self.battle = None;
    }
}

#[wasm_bindgen]
pub fn warmup_assets() -> String {
    let a = assets();
    json!({
        "ok": true,
        "schemaVersion": REFUGE_SCHEMA_VERSION,
        "policyEpoch": nc2000_bot::compiled_preview::POLICY_EPOCH,
        "castlePolicyEpoch": nc2000_bot::compiled_preview::CASTLE_POLICY_EPOCH,
        "teamPoolCount": a.team_pool.len(),
        "battleAdaptiveCap": a.prod_battle_adaptive_cap,
        "previewIters": a.prod_preview_iters,
        "searchC": a.prod_search_c,
    })
    .to_string()
}

fn i18n_species_jp(a: &SharedAssets, raw: &str) -> String {
    let id = toid(raw);
    a.i18n
        .species
        .get(&id)
        .cloned()
        .unwrap_or_else(|| raw.to_string())
}

fn i18n_move_jp(a: &SharedAssets, raw: &str) -> String {
    let id = toid(raw);
    a.i18n
        .moves
        .get(&id)
        .cloned()
        .unwrap_or_else(|| raw.to_string())
}

fn i18n_item_jp(a: &SharedAssets, raw: &str) -> String {
    let id = toid(raw);
    a.i18n
        .items
        .get(&id)
        .cloned()
        .unwrap_or_else(|| raw.to_string())
}

fn type_jp(ty: &str) -> &str {
    match ty {
        "normal" => "ノーマル",
        "fire" => "ほのお",
        "water" => "みず",
        "electric" => "でんき",
        "grass" => "くさ",
        "ice" => "こおり",
        "fighting" => "かくとう",
        "poison" => "どく",
        "ground" => "じめん",
        "flying" => "ひこう",
        "psychic" => "エスパー",
        "bug" => "むし",
        "rock" => "いわ",
        "ghost" => "ゴースト",
        "dragon" => "ドラゴン",
        "dark" => "あく",
        "steel" => "はがね",
        other => other,
    }
}

fn localize_finding_ja(a: &SharedAssets, f: &Value) -> String {
    let code = f.get("code").and_then(Value::as_str).unwrap_or("unknown");
    let str_field = |k: &str| f.get(k).and_then(Value::as_str).unwrap_or("?");
    let num_field = |k: &str| {
        f.get(k)
            .and_then(|v| v.as_i64().map(|n| n.to_string()).or_else(|| v.as_str().map(String::from)))
            .unwrap_or_else(|| "?".to_string())
    };
    let anchor = match (f.get("slot").and_then(Value::as_u64), f.get("mon").and_then(Value::as_str)) {
        (Some(slot), Some(mon)) => Some(format!("{}匹目({})", slot + 1, i18n_species_jp(a, mon))),
        (Some(slot), None) => Some(format!("{}匹目", slot + 1)),
        _ => None,
    };

    let body = match code {
        "json-invalid" => format!("パーティデータの形式が正しくありません: {}", str_field("detail")),
        "team-size" => {
            if f.get("min").is_some() {
                format!(
                    "パーティには{}匹以上必要です（現在{}匹）",
                    num_field("min"),
                    num_field("size")
                )
            } else {
                format!(
                    "パーティは最大{}匹までです（現在{}匹）",
                    num_field("max"),
                    num_field("size")
                )
            }
        }
        "species-clause" => "同じポケモンが複数います（同一種族禁止）".to_string(),
        "item-clause" => format!("同じアイテムが重複しています：{}", i18n_item_jp(a, str_field("item"))),
        "nickname-clause" => format!("ニックネームが重複しています：{}", str_field("name")),
        "level-sum" => format!(
            "レベルの低い3匹の合計が{}となり、合計上限{}を超えています",
            num_field("sum"),
            num_field("limit")
        ),
        "level-sum-highest" => format!(
            "レベル{}のポケモンはどの3匹に入れても合計上限{}を超えます",
            num_field("level"),
            num_field("limit")
        ),
        "species-unknown" => format!("不明なポケモンです：「{}」", str_field("species")),
        "species-banned" => "このルールでは使用禁止のポケモンです".to_string(),
        "level-min" => format!("レベル{}は下限({})未満です", num_field("level"), num_field("min")),
        "level-max" => format!("レベル{}は上限({})を超えています", num_field("level"), num_field("max")),
        "species-underleveled" => format!(
            "レベル{}以上が必要です（進化レベル制限／現在レベル{}）",
            num_field("min"),
            num_field("level")
        ),
        "move-none" => "技が1つも設定されていません".to_string(),
        "move-count" => format!(
            "技が多すぎます（{}個／最大{}個）",
            num_field("count"),
            num_field("max")
        ),
        "move-unknown" => format!("不明な技です：「{}」", i18n_move_jp(a, str_field("move"))),
        "move-duplicate" => format!("同じ技が重複しています：{}", i18n_move_jp(a, str_field("move"))),
        "move-ohko" => format!("一撃必殺技（{}）は使用禁止です", i18n_move_jp(a, str_field("move"))),
        "move-illegal" => format!("「{}」は習得できません", i18n_move_jp(a, str_field("move"))),
        "move-level" => format!(
            "「{}」の習得にはレベル{}以上が必要です（現在レベル{}）",
            i18n_move_jp(a, str_field("move")),
            num_field("min"),
            num_field("level")
        ),
        "move-combo-illegal" => {
            let mvs = f
                .get("moves")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|m| i18n_move_jp(a, m))
                        .collect::<Vec<_>>()
                        .join("・")
                })
                .unwrap_or_default();
            format!("技の組み合わせ（{}）は両立できません", mvs)
        }
        "move-combo-level" => {
            let mvs = f
                .get("moves")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|m| i18n_move_jp(a, m))
                        .collect::<Vec<_>>()
                        .join("・")
                })
                .unwrap_or_default();
            format!(
                "技の組み合わせ（{}）にはレベル{}以上が必要です（現在レベル{}）",
                mvs,
                num_field("min"),
                num_field("level")
            )
        }
        "hp-type-conflict" => format!(
            "めざめるパワーのタイプ指定が競合しています（{}／{}）",
            type_jp(str_field("a")),
            type_jp(str_field("b"))
        ),
        "hp-type-mismatch" => format!(
            "めざめるパワーのタイプ指定（{}）と個体値から決まるタイプ（{}）が一致しません",
            type_jp(str_field("want")),
            type_jp(str_field("derived"))
        ),
        "item-unknown" => format!("不明なアイテムです：「{}」", str_field("item")),
        "item-castle-inert" => {
            let item_jp = i18n_item_jp(a, str_field("item"));
            let sug = str_field("suggested");
            if !sug.is_empty() && sug != "?" {
                format!(
                    "「{}」は城の仕様上、効果が発動しません（{}の指定ミスの可能性があります）",
                    item_jp,
                    i18n_item_jp(a, sug)
                )
            } else {
                format!("「{}」は城の仕様上、効果が発動しません", item_jp)
            }
        }
        "iv-range" => format!("個体値が範囲外です（{}={}）", str_field("stat"), num_field("value")),
        "dv-spc" => "とくこう・とくぼうの個体値は同じ値にする必要があります".to_string(),
        "dv-hp" => format!("HPの個体値は他の個体値から決まる値({})にしてください", num_field("expected")),
        "dv-gender" => "性別とこうげき個体値が矛盾しています".to_string(),
        "dv-shiny" => "色違い設定と個体値が一致しません".to_string(),
        "unown-forme" => "アンノーンの個体値は対応フォルム（A）の配分に調整されました".to_string(),
        "hp-type-dvs" => format!(
            "めざめるパワー（{}）の個体値配分に調整されました",
            type_jp(str_field("type"))
        ),
        "ev-range" => format!("努力値が範囲外です（{}={}）", str_field("stat"), num_field("value")),
        "ev-spc" => "とくこう・とくぼうの努力値は同じ値にする必要があります".to_string(),
        "ev-zero" => "努力値がすべて0です".to_string(),
        "ev-effort-impossible" => {
            let min_e = f.get("minEffort").and_then(Value::as_u64);
            if let Some(m) = min_e {
                format!("城の育成ルール上、この努力レベル配分は再現できません（最小努力レベル：{}）", m)
            } else {
                "城の育成ルール上、この努力レベル配分は再現できません".to_string()
            }
        }
        "ev-effort-unverified" => "この努力レベル配分は城の検証表に未登録です".to_string(),
        "ev-tyrogue-evolution" => {
            "バルキー進化系の個体値・努力値条件に注意が必要です".to_string()
        }
        "nickname-length" => format!("ニックネームが長すぎます（最大{}文字）", num_field("max")),
        "nickname-species" => format!("ニックネーム「{}」は他のポケモン名と紛らわしいです", str_field("name")),
        other => format!("ルール確認項目（{}）", other),
    };

    match anchor {
        Some(prefix) => format!("{prefix}：{body}"),
        None => body,
    }
}

fn disambiguate_duplicate_nicks(dex: &Dex, sets: &mut [PokemonSet]) {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for s in sets.iter() {
        *counts.entry(toid(&s.species)).or_insert(0) += 1;
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    for s in sets.iter_mut() {
        let sid = toid(&s.species);
        if counts.get(&sid).copied().unwrap_or(0) > 1 {
            let occ = seen.entry(sid.clone()).or_insert(0);
            *occ += 1;
            let base = dex
                .species
                .id(&sid)
                .map(|id| dex.species.get(id).name.as_str())
                .unwrap_or(s.species.as_str());
            s.name = format!("{base}#{occ}");
        }
    }
}

fn apply_side_ppups(dex: &Dex, battle: &mut Battle, side_idx: usize, ppups_per_mon: &[Vec<u8>]) {
    for (slot_idx, ppups) in ppups_per_mon.iter().enumerate() {
        if let Some(mon) = battle.sides[side_idx].roster.get_mut(slot_idx) {
            for (m_idx, &pp_up) in ppups.iter().enumerate() {
                if m_idx < mon.base_move_slots.len() {
                    let move_id = mon.base_move_slots[m_idx].id;
                    let ms = dex.move_static(move_id);
                    let eff_up = if ms.no_pp_boosts { 0 } else { (pp_up.min(3)) as i32 };
                    let pp = ms.pp * (5 + eff_up) / 5;
                    mon.base_move_slots[m_idx].pp = pp;
                    mon.base_move_slots[m_idx].maxpp = pp;
                }
                if m_idx < mon.move_slots.len() {
                    let move_id = mon.move_slots[m_idx].id;
                    let ms = dex.move_static(move_id);
                    let eff_up = if ms.no_pp_boosts { 0 } else { (pp_up.min(3)) as i32 };
                    let pp = ms.pp * (5 + eff_up) / 5;
                    mon.move_slots[m_idx].pp = pp;
                    mon.move_slots[m_idx].maxpp = pp;
                }
            }
        }
    }
}

fn eval_validate_team_inner(input_json: &str, format: &str) -> Value {
    let a = assets();
    let (raw_sets_json, ppups): (String, Vec<Vec<u8>>) = if format == "js_mons" {
        let mons: Vec<JsMonSpec> = match serde_json::from_str(input_json) {
            Ok(v) => v,
            Err(e) => {
                return json!({
                    "ok": false,
                    "fatalError": format!("パーティデータの形式が正しくありません: {e}"),
                });
            }
        };
        if mons.is_empty() || mons.len() > 6 {
            return json!({
                "ok": false,
                "fatalError": format!("パーティは1〜6匹で指定してください（現在{}匹）。", mons.len()),
            });
        }
        let mut sets = Vec::with_capacity(mons.len());
        let mut all_ppups = Vec::with_capacity(mons.len());
        for (i, m) in mons.iter().enumerate() {
            match js_mon_to_pokemon_set(&a.dex, m, None) {
                Ok((set, pp, _raw_item)) => {
                    sets.push(set);
                    all_ppups.push(pp);
                }
                Err(e) => {
                    return json!({
                        "ok": false,
                        "fatalError": format!("{}匹目：{}", i + 1, e),
                    });
                }
            }
        }
        match serde_json::to_string(&sets) {
            Ok(s) => (s, all_ppups),
            Err(e) => {
                return json!({
                    "ok": false,
                    "fatalError": format!("パーティデータの変換に失敗しました: {e}"),
                });
            }
        }
    } else {
        let raw_val: Value = match serde_json::from_str(input_json) {
            Ok(v) => v,
            Err(e) => {
                return json!({
                    "ok": false,
                    "fatalError": format!("相手パーティのJSON形式が正しくありません: {e}"),
                });
            }
        };
        let arr = match raw_val.as_array() {
            Some(v) => v,
            None => {
                return json!({
                    "ok": false,
                    "fatalError": "パーティは配列形式で指定してください。",
                });
            }
        };
        if arr.is_empty() || arr.len() > 6 {
            return json!({
                "ok": false,
                "fatalError": format!("パーティは1〜6匹で指定してください（現在{}匹）。", arr.len()),
            });
        }
        (input_json.to_string(), Vec::new())
    };

    let canon = canonicalize_team_with_ruleset(
        &a.dex,
        &a.learnsets,
        &raw_sets_json,
        Ruleset::castle_free(),
    );

    let errors = canon
        .get("errors")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let applied = canon
        .get("applied")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let extra_warnings = canon
        .get("warnings")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let fatal_codes = [
        "json-invalid",
        "species-unknown",
        "move-unknown",
        "item-unknown",
        "move-none",
    ];
    let fatal_msgs: Vec<String> = errors
        .iter()
        .filter(|f| {
            f.get("code")
                .and_then(Value::as_str)
                .is_some_and(|c| fatal_codes.contains(&c))
        })
        .map(|f| localize_finding_ja(a, f))
        .collect();
    if !fatal_msgs.is_empty() {
        return json!({
            "ok": false,
            "fatalError": fatal_msgs.join("\n"),
        });
    }

    let Some(team_val) = canon.get("team") else {
        return json!({
            "ok": false,
            "fatalError": "パーティを正規化できませんでした。",
        });
    };
    let sets: Vec<PokemonSet> = match serde_json::from_value(team_val.clone()) {
        Ok(s) => s,
        Err(e) => {
            return json!({
                "ok": false,
                "fatalError": format!("パーティデータの読み込みに失敗しました: {e}"),
            });
        }
    };
    if sets.is_empty() || sets.len() > 6 {
        return json!({
            "ok": false,
            "fatalError": format!("パーティは1〜6匹で指定してください（現在{}匹）。", sets.len()),
        });
    }

    let mut sorted_lvs: Vec<u32> = sets.iter().map(|s| s.level as u32).collect();
    sorted_lvs.sort_unstable();
    let pick_k = sorted_lvs.len().min(3);
    let min_pick_sum: u32 = sorted_lvs.iter().take(pick_k).sum();
    let has_level_sum_err = errors.iter().any(|f| {
        matches!(
            f.get("code").and_then(Value::as_str),
            Some("level-sum" | "level-sum-highest")
        )
    });
    let relaxed = min_pick_sum > MAX_TOTAL_LEVEL_CAP || has_level_sum_err;

    // Smoke-check Battle construction so malformed inputs fail loudly before starting workers.
    let mut check_sets = sets.clone();
    disambiguate_duplicate_nicks(&a.dex, &mut check_sets);
    let mut check_battle = match Battle::from_fixture_with_ruleset(
        &a.dex,
        "1,2,3,4",
        &check_sets,
        &check_sets,
        Ruleset::castle_free(),
    ) {
        Ok(b) => b,
        Err(e) => {
            return json!({
                "ok": false,
                "fatalError": format!("対戦の初期化確認に失敗しました: {e:?}"),
            });
        }
    };
    if relaxed {
        check_battle.preview_level_caps = [None, None];
    }
    if check_battle.legal_choices(&a.dex, 0).is_empty() {
        return json!({
            "ok": false,
            "fatalError": "このパーティでは選出できる組み合わせがありません。",
        });
    }

    let mut warnings_out = Vec::new();
    for f in errors.iter().chain(extra_warnings.iter()) {
        warnings_out.push(json!({
            "severity": f.get("severity").and_then(Value::as_str).unwrap_or("error"),
            "code": f.get("code").and_then(Value::as_str).unwrap_or("unknown"),
            "text": localize_finding_ja(a, f),
        }));
    }
    if min_pick_sum > MAX_TOTAL_LEVEL_CAP && !has_level_sum_err {
        warnings_out.push(json!({
            "severity": "error",
            "code": "level-sum",
            "text": format!(
                "選出する{}匹のレベル合計が{}となり、合計上限{}を超えています",
                pick_k, min_pick_sum, MAX_TOTAL_LEVEL_CAP
            ),
        }));
    }
    let user_mutation_codes = [
        "unown-forme",
        "hp-type-dvs",
        "dv-spc",
        "dv-hp",
        "iv-range",
        "ev-range",
        "ev-spc",
        "ev-zero",
        "move-duplicate",
    ];
    for f in &applied {
        let code = f.get("code").and_then(Value::as_str).unwrap_or("");
        if user_mutation_codes.contains(&code) {
            warnings_out.push(json!({
                "severity": "warning",
                "code": code,
                "text": localize_finding_ja(a, f),
            }));
        }
    }

    json!({
        "ok": true,
        "fatalError": Value::Null,
        "sets": sets,
        "ppups": ppups,
        "relaxed": relaxed,
        "warnings": warnings_out,
    })
}

/// Return the default opponent distribution (`data/team-pool-v5/team-pool.json`).
#[wasm_bindgen]
pub fn eval_default_opponents() -> String {
    let a = assets();
    let teams: Vec<Value> = a
        .team_pool
        .iter()
        .map(|t| {
            json!({
                "id": t.id,
                "weight": t.draw_weight,
                "sets": t.sets,
            })
        })
        .collect();
    json!({ "teams": teams }).to_string()
}

/// Validate and canonicalize a team under `Ruleset::castle_free()` (`CastleJpEvents`).
/// `format` is `"js_mons"` (from PD0 / GUI editor) or `"sets"` (engine `PokemonSet[]` JSON).
#[wasm_bindgen]
pub fn eval_validate_team(input_json: String, format: String) -> String {
    eval_validate_team_inner(&input_json, &format).to_string()
}

/// Step-by-step bot-vs-bot evaluator match running `Ruleset::castle_free()` and
/// symmetric `gen2-castle-bot` (`policy-v14`) on both sides inside a Web Worker.
#[wasm_bindgen]
pub struct EvalMatch {
    battle: Battle,
    agents: [Gen2CastleRefugeAgent; 2],
    player_side: usize,
    turn_limit: u32,
    pending_side: Option<usize>,
    pending_choices: [Option<SearchChoice>; 2],
    outcome: Option<&'static str>,
    seed_str: String,
    p1_sets: Vec<PokemonSet>,
    p2_sets: Vec<PokemonSet>,
    has_custom_ppups: bool,
    selections: [Option<Vec<u8>>; 2],
    rounds: Vec<[Option<String>; 2]>,
    replay_rounds: Vec<[Option<SearchChoice>; 2]>,
    win_rate_trace: Vec<Value>,
}

fn has_non_default_ppups(dex: &Dex, sets: &[PokemonSet], ppups: &[Vec<u8>]) -> bool {
    for (slot, row) in ppups.iter().enumerate() {
        let Some(set) = sets.get(slot) else {
            continue;
        };
        for (m_idx, &p) in row.iter().enumerate() {
            let Some(mv_name) = set.moves.get(m_idx) else {
                continue;
            };
            let mv_id = dex.moves.id(&toid(mv_name));
            let no_boosts = mv_id.is_some_and(|id| dex.move_static(id).no_pp_boosts);
            if !no_boosts && p < 3 {
                return true;
            }
        }
    }
    false
}

impl EvalMatch {
    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        p1_sets_json: &str,
        p1_ppups_json: &str,
        p1_relaxed: bool,
        p2_sets_json: &str,
        p2_ppups_json: &str,
        p2_relaxed: bool,
        player_side: u8,
        battle_seed_word: u32,
        agent0_seed_word: u32,
        agent1_seed_word: u32,
        turn_limit: u32,
        battle_iters: u32,
        preview_iters: u32,
    ) -> Result<Self, String> {
        if player_side > 1 {
            return Err("player_side は 0 または 1 を指定してください。".into());
        }
        let a = assets();
        let mut p1_sets: Vec<PokemonSet> = serde_json::from_str(p1_sets_json)
            .map_err(|e| format!("1P側パーティの読み込みに失敗しました: {e}"))?;
        let mut p2_sets: Vec<PokemonSet> = serde_json::from_str(p2_sets_json)
            .map_err(|e| format!("2P側パーティの読み込みに失敗しました: {e}"))?;
        let p1_ppups: Vec<Vec<u8>> = if p1_ppups_json.trim().is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(p1_ppups_json)
                .map_err(|e| format!("1P側PPアップの読み込みに失敗しました: {e}"))?
        };
        let p2_ppups: Vec<Vec<u8>> = if p2_ppups_json.trim().is_empty() {
            Vec::new()
        } else {
            serde_json::from_str(p2_ppups_json)
                .map_err(|e| format!("2P側PPアップの読み込みに失敗しました: {e}"))?
        };

        disambiguate_duplicate_nicks(&a.dex, &mut p1_sets);
        disambiguate_duplicate_nicks(&a.dex, &mut p2_sets);

        let mut seed_rng = SplitMix64::new((battle_seed_word as u64) ^ 0x9e3779b97f4a7c15);
        let seed_str = seed_rng.battle_seed();

        let mut battle = Battle::from_fixture_with_ruleset(
            &a.dex,
            &seed_str,
            &p1_sets,
            &p2_sets,
            Ruleset::castle_free(),
        )
        .map_err(|e| format!("計測対戦の初期化に失敗しました: {e:?}"))?;

        battle.preview_level_caps = [
            if p1_relaxed { None } else { Some(MAX_TOTAL_LEVEL_CAP) },
            if p2_relaxed { None } else { Some(MAX_TOTAL_LEVEL_CAP) },
        ];
        if !p1_ppups.is_empty() {
            apply_side_ppups(&a.dex, &mut battle, 0, &p1_ppups);
        }
        if !p2_ppups.is_empty() {
            apply_side_ppups(&a.dex, &mut battle, 1, &p2_ppups);
        }

        let has_custom_ppups = has_non_default_ppups(&a.dex, &p1_sets, &p1_ppups)
            || has_non_default_ppups(&a.dex, &p2_sets, &p2_ppups);

        let use_adaptive = battle_iters == 0;
        let effective_battle_iters = if battle_iters == 0 {
            a.prod_battle_adaptive_cap
        } else {
            battle_iters.max(200)
        };
        let effective_preview_iters = if preview_iters == 0 {
            a.prod_preview_iters
        } else {
            preview_iters.max(200)
        };
        let make_agent = |side: usize, own_sets: &[PokemonSet], seed_word: u32| {
            let mut r = SplitMix64::new((seed_word as u64) ^ 0xbf58476d1ce4e5b9);
            Gen2CastleRefugeAgent::new(
                side,
                own_sets,
                &a.castle_pool,
                r.next(),
                effective_battle_iters,
                effective_preview_iters,
                use_adaptive,
            )
        };

        let mut agents = [
            make_agent(0, &p1_sets, agent0_seed_word),
            make_agent(1, &p2_sets, agent1_seed_word),
        ];
        let _ = agents[0].sync_channel(&mut battle, &a.dex);
        let _ = agents[1].sync_channel(&mut battle, &a.dex);

        Ok(Self {
            battle,
            agents,
            player_side: player_side as usize,
            turn_limit: turn_limit.max(1),
            pending_side: None,
            pending_choices: [None, None],
            outcome: None,
            seed_str,
            p1_sets,
            p2_sets,
            has_custom_ppups,
            selections: [None, None],
            rounds: Vec::new(),
            replay_rounds: Vec::new(),
            win_rate_trace: Vec::new(),
        })
    }

    fn map_outcome(&self, o: Outcome) -> &'static str {
        match (o, self.player_side) {
            (Outcome::Tie, _) => "tie",
            (Outcome::P1Win, 0) | (Outcome::P2Win, 1) => "win",
            (Outcome::P1Win, 1) | (Outcome::P2Win, 0) => "loss",
            _ => "tie",
        }
    }

    fn encode_kifu(&self) -> Option<String> {
        if self.has_custom_ppups {
            return None;
        }
        let a = assets();
        let replay = Replay {
            teams: [self.p1_sets.clone(), self.p2_sets.clone()],
            seed: self.seed_str.clone(),
            caps: self.battle.preview_level_caps,
            open: false,
            bot_side: 1 - self.player_side,
            ruleset: self.battle.ruleset,
            rounds: self.replay_rounds.clone(),
        };
        replay.encode(&a.dex).ok()
    }

    fn finish_json(&self, outcome: &'static str, turns: u32) -> Value {
        let p_sel = self.selections[self.player_side].clone();
        let o_sel = self.selections[1 - self.player_side].clone();
        json!({
            "done": true,
            "outcome": outcome,
            "turns": turns,
            "seedStr": self.seed_str,
            "log": self.battle.log,
            "selections": {
                "p1": self.selections[0],
                "p2": self.selections[1],
                "player": p_sel,
                "opponent": o_sel,
            },
            "winRateTrace": self.win_rate_trace,
            "rounds": self.rounds,
            "kifu": self.encode_kifu(),
        })
    }

    fn step_inner(&mut self, slice_iters: u32) -> Result<Value, String> {
        let a = assets();
        if let Some(outcome) = self.outcome {
            let turns = if outcome == "cap" {
                self.turn_limit
            } else {
                self.battle.turn as u32
            };
            return Ok(self.finish_json(outcome, turns));
        }
        if let Some(o) = self.battle.outcome() {
            let outcome = self.map_outcome(o);
            self.outcome = Some(outcome);
            return Ok(self.finish_json(outcome, self.battle.turn as u32));
        }
        if (self.battle.turn as u32) > self.turn_limit {
            self.outcome = Some("cap");
            return Ok(self.finish_json("cap", self.turn_limit));
        }

        if self.pending_side.is_none() {
            let mut next_side = None;
            for s in 0..2 {
                if self.pending_choices[s].is_none() && !self.battle.legal_choices(&a.dex, s).is_empty() {
                    next_side = Some(s);
                    break;
                }
            }
            let Some(s) = next_side else {
                return Err("対戦の次の行動要求が見つかりません。".into());
            };
            let legal = self.battle.legal_choices(&a.dex, s);
            self.agents[s].prepare_decision(&mut self.battle, &a.dex, &legal);
            self.pending_side = Some(s);
        }

        let s = self.pending_side.unwrap();
        let st = self.agents[s].step_decision(slice_iters.max(1));
        if !st.done {
            return Ok(json!({
                "done": false,
                "turn": self.battle.turn,
                "side": s,
                "isPreview": st.is_preview,
                "iterations": st.iterations,
                "target": st.target,
            }));
        }

        let legal = self.battle.legal_choices(&a.dex, s);
        let chosen = self.agents[s].choose(&mut self.battle, &a.dex, &legal);
        if let SearchChoice::Team(slots) = chosen {
            let picked: Vec<u8> = slots.into_iter().filter(|&x| x != 0).collect();
            self.selections[s] = Some(picked);
        }
        if s == self.player_side {
            self.win_rate_trace.push(json!({
                "turn": self.battle.turn,
                "round": self.rounds.len(),
                "isPreview": st.is_preview,
                "choice": chosen.to_input(&a.dex),
                "winRate": self.agents[s].last_decision_value(),
                "iterations": self.agents[s].last_decision_iterations(),
            }));
        }
        self.pending_choices[s] = Some(chosen);
        self.pending_side = None;

        let another_needed = (0..2).any(|k| {
            self.pending_choices[k].is_none() && !self.battle.legal_choices(&a.dex, k).is_empty()
        });
        if !another_needed {
            let choices = self.pending_choices;
            self.pending_choices = [None, None];
            self.replay_rounds.push(choices);
            self.rounds.push([
                choices[0].map(|c| c.to_input(&a.dex)),
                choices[1].map(|c| c.to_input(&a.dex)),
            ]);
            self.battle
                .apply_choices(&a.dex, choices)
                .map_err(|e| format!("ターンの進行に失敗しました: {e:?}"))?;
            if let Some(o) = self.battle.outcome() {
                let outcome = self.map_outcome(o);
                self.outcome = Some(outcome);
                return Ok(self.finish_json(outcome, self.battle.turn as u32));
            }
            if (self.battle.turn as u32) > self.turn_limit {
                self.outcome = Some("cap");
                return Ok(self.finish_json("cap", self.turn_limit));
            }
        }

        Ok(json!({
            "done": false,
            "turn": self.battle.turn,
            "side": s,
            "isPreview": st.is_preview,
            "iterations": st.iterations,
            "target": st.target,
        }))
    }
}

#[wasm_bindgen]
impl EvalMatch {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        p1_sets_json: String,
        p1_ppups_json: String,
        p1_relaxed: bool,
        p2_sets_json: String,
        p2_ppups_json: String,
        p2_relaxed: bool,
        player_side: u8,
        battle_seed_word: u32,
        agent0_seed_word: u32,
        agent1_seed_word: u32,
        turn_limit: u32,
        battle_iters: u32,
        preview_iters: u32,
    ) -> Result<EvalMatch, JsValue> {
        Self::new_inner(
            &p1_sets_json,
            &p1_ppups_json,
            p1_relaxed,
            &p2_sets_json,
            &p2_ppups_json,
            p2_relaxed,
            player_side,
            battle_seed_word,
            agent0_seed_word,
            agent1_seed_word,
            turn_limit,
            battle_iters,
            preview_iters,
        )
        .map_err(|e| JsValue::from_str(&e))
    }

    pub fn step(&mut self, slice_iters: u32) -> Result<String, JsValue> {
        self.step_inner(slice_iters)
            .map(|v| v.to_string())
            .map_err(|e| JsValue::from_str(&e))
    }
}

/// Render a raw PS protocol log JSON array (`string[]`) into Japanese Castle HTML
/// using the authoritative `CastleLogRenderer`.
#[wasm_bindgen]
pub fn eval_render_log_html(log_json: String, p1_name: String, p2_name: String) -> Result<String, JsValue> {
    eval_render_log_html_inner(&log_json, &p1_name, &p2_name).map_err(|e| JsValue::from_str(&e))
}

fn eval_render_log_html_inner(log_json: &str, p1_name: &str, p2_name: &str) -> Result<String, String> {
    let a = assets();
    let lines: Vec<String> =
        serde_json::from_str(log_json).map_err(|e| format!("ログ配列の読み込みに失敗しました: {e}"))?;
    let mut renderer = CastleLogRenderer::new(p1_name.to_string(), p2_name.to_string());
    Ok(renderer.consume_new_lines(&lines, &a.dex, &a.i18n))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReplaySpecInput {
    kifu: Option<String>,
    p1_sets: Option<Vec<PokemonSet>>,
    p2_sets: Option<Vec<PokemonSet>>,
    #[serde(default)]
    p1_ppups: Vec<Vec<u8>>,
    #[serde(default)]
    p2_ppups: Vec<Vec<u8>>,
    #[serde(default)]
    p1_relaxed: bool,
    #[serde(default)]
    p2_relaxed: bool,
    battle_seed: Option<u32>,
    seed_str: Option<String>,
    #[serde(default)]
    rounds: Vec<[Option<String>; 2]>,
    player_side: Option<usize>,
    p1_name: Option<String>,
    p2_name: Option<String>,
}

struct PreparedReplay {
    p1_sets: Vec<PokemonSet>,
    p2_sets: Vec<PokemonSet>,
    p1_ppups: Vec<Vec<u8>>,
    p2_ppups: Vec<Vec<u8>>,
    caps: [Option<u32>; 2],
    seed_str: String,
    ruleset: Ruleset,
    player_side: usize,
    kifu: Option<String>,
    rounds_raw: Vec<[Option<String>; 2]>,
    rounds_typed: Option<Vec<[Option<SearchChoice>; 2]>>,
    p1_name: String,
    p2_name: String,
}

fn prepare_replay(spec_json: &str) -> Result<PreparedReplay, String> {
    let a = assets();
    let input: ReplaySpecInput =
        serde_json::from_str(spec_json).map_err(|e| format!("リプレイ指定の解析に失敗しました: {e}"))?;

    if let Some(code) = input.kifu.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let replay = Replay::decode(&a.dex, code)
            .map_err(|e| format!("棋譜コードの復元に失敗しました: {e}"))?;
        let player_side = input.player_side.unwrap_or(1 - replay.bot_side.min(1));
        let p1_name = input
            .p1_name
            .unwrap_or_else(|| if player_side == 0 { "自分(1P)".into() } else { "相手(1P)".into() });
        let p2_name = input
            .p2_name
            .unwrap_or_else(|| if player_side == 1 { "自分(2P)".into() } else { "相手(2P)".into() });
        let rounds_raw: Vec<[Option<String>; 2]> = replay
            .rounds
            .iter()
            .map(|r| [r[0].map(|c| c.to_input(&a.dex)), r[1].map(|c| c.to_input(&a.dex))])
            .collect();
        let [p1_sets, p2_sets] = replay.teams;
        return Ok(PreparedReplay {
            p1_sets,
            p2_sets,
            p1_ppups: Vec::new(),
            p2_ppups: Vec::new(),
            caps: replay.caps,
            seed_str: replay.seed,
            ruleset: replay.ruleset,
            player_side,
            kifu: Some(code.to_string()),
            rounds_raw,
            rounds_typed: Some(replay.rounds),
            p1_name,
            p2_name,
        });
    }

    let mut p1_sets = input
        .p1_sets
        .ok_or_else(|| "1P側パーティまたは棋譜コードが必要です。".to_string())?;
    let mut p2_sets = input
        .p2_sets
        .ok_or_else(|| "2P側パーティまたは棋譜コードが必要です。".to_string())?;
    disambiguate_duplicate_nicks(&a.dex, &mut p1_sets);
    disambiguate_duplicate_nicks(&a.dex, &mut p2_sets);

    let seed_str = if let Some(s) = input.seed_str.filter(|s| !s.trim().is_empty()) {
        s
    } else if let Some(w) = input.battle_seed {
        let mut seed_rng = SplitMix64::new((w as u64) ^ 0x9e3779b97f4a7c15);
        seed_rng.battle_seed()
    } else {
        return Err("battleSeed または seedStr が必要です。".into());
    };
    let player_side = input.player_side.unwrap_or(0).min(1);
    let p1_name = input
        .p1_name
        .unwrap_or_else(|| if player_side == 0 { "自分(1P)".into() } else { "相手(1P)".into() });
    let p2_name = input
        .p2_name
        .unwrap_or_else(|| if player_side == 1 { "自分(2P)".into() } else { "相手(2P)".into() });

    Ok(PreparedReplay {
        p1_sets,
        p2_sets,
        p1_ppups: input.p1_ppups,
        p2_ppups: input.p2_ppups,
        caps: [
            if input.p1_relaxed { None } else { Some(MAX_TOTAL_LEVEL_CAP) },
            if input.p2_relaxed { None } else { Some(MAX_TOTAL_LEVEL_CAP) },
        ],
        seed_str,
        ruleset: Ruleset::castle_free(),
        player_side,
        kifu: None,
        rounds_raw: input.rounds,
        rounds_typed: None,
        p1_name,
        p2_name,
    })
}

impl PreparedReplay {
    fn init_battle(&self, dex: &Dex) -> Result<Battle, String> {
        let mut battle = Battle::from_fixture_with_ruleset(
            dex,
            &self.seed_str,
            &self.p1_sets,
            &self.p2_sets,
            self.ruleset,
        )
        .map_err(|e| format!("リプレイの初期化に失敗しました: {e:?}"))?;
        battle.preview_level_caps = self.caps;
        if !self.p1_ppups.is_empty() {
            apply_side_ppups(dex, &mut battle, 0, &self.p1_ppups);
        }
        if !self.p2_ppups.is_empty() {
            apply_side_ppups(dex, &mut battle, 1, &self.p2_ppups);
        }
        Ok(battle)
    }

    fn resolve_round(&self, dex: &Dex, battle: &mut Battle, round_idx: usize) -> Result<[Option<SearchChoice>; 2], String> {
        if let Some(ref typed) = self.rounds_typed {
            return typed
                .get(round_idx)
                .copied()
                .ok_or_else(|| format!("ラウンド {round_idx} が範囲外です。"));
        }
        let raw = self
            .rounds_raw
            .get(round_idx)
            .ok_or_else(|| format!("ラウンド {round_idx} が範囲外です。"))?;
        let mut out = [None, None];
        for side in 0..2 {
            let legal = battle.legal_choices(dex, side);
            match (&raw[side], legal.is_empty()) {
                (Some(inp), false) => {
                    let found = find_choice(dex, &legal, inp).ok_or_else(|| {
                        format!("ラウンド {round_idx} (side {side}) の行動 '{inp}' が合法手に見つかりません。")
                    })?;
                    out[side] = Some(found);
                }
                (None, false) => {
                    return Err(format!("ラウンド {round_idx} (side {side}) の必須行動が欠落しています。"));
                }
                (Some(inp), true) => {
                    return Err(format!("ラウンド {round_idx} (side {side}) は待機ターンですが行動 '{inp}' が指定されています。"));
                }
                (None, true) => {}
            }
        }
        Ok(out)
    }

    fn round_count(&self) -> usize {
        self.rounds_typed
            .as_ref()
            .map_or(self.rounds_raw.len(), Vec::len)
    }
}

fn eval_battle_state_json(battle: &Battle, dex: &Dex, i18n: &RawI18nJa) -> Value {
    let weather = battle.field.weather.map(|w| dex.conds.key(w).to_string());
    let sides: Vec<Value> = (0..2)
        .map(|s| {
            let sd = &battle.sides[s];
            let active_idx = sd
                .active
                .and_then(|slot| sd.party.iter().position(|&p| p == slot));
            let side_conds: Vec<Value> = sd
                .side_conditions
                .iter()
                .map(|(cid, st)| {
                    json!({
                        "id": dex.conds.key(*cid),
                        "duration": st.duration,
                    })
                })
                .collect();
            let party: Vec<Value> = sd
                .party
                .iter()
                .map(|&slot| {
                    let p = &sd.roster[slot as usize];
                    let sp_key = dex.species.key(p.species);
                    let item_key = p.item.map(|id| dex.items.key(id)).unwrap_or("");
                    let boosts = json!({
                        "atk": p.boosts[0],
                        "def": p.boosts[1],
                        "spa": p.boosts[2],
                        "spd": p.boosts[3],
                        "spe": p.boosts[4],
                        "acc": p.boosts[5],
                        "eva": p.boosts[6],
                    });
                    let volatiles: Vec<String> = p
                        .volatiles
                        .iter()
                        .map(|(cid, _)| dex.conds.key(*cid).to_string())
                        .collect();
                    let moves: Vec<Value> = p
                        .move_slots
                        .iter()
                        .map(|m| {
                            let mk = dex.moves.key(m.id);
                            json!({
                                "id": mk,
                                "jp": jp_move(i18n, dex, mk),
                                "pp": m.pp,
                                "maxPp": m.maxpp,
                            })
                        })
                        .collect();
                    let item_jp = if item_key.is_empty() {
                        String::new()
                    } else {
                        jp_item(i18n, dex, item_key)
                    };
                    json!({
                        "slot": slot,
                        "species": sp_key,
                        "speciesJp": jp_species(i18n, dex, sp_key),
                        "level": p.level,
                        "hp": p.hp.max(0),
                        "maxHp": p.maxhp,
                        "fainted": p.fainted || p.hp <= 0,
                        "status": if p.fainted { "fnt" } else { p.status.as_str() },
                        "item": item_key,
                        "itemJp": item_jp,
                        "boosts": boosts,
                        "volatiles": volatiles,
                        "moves": moves,
                    })
                })
                .collect();
            json!({
                "active": active_idx,
                "pokemonLeft": sd.pokemon_left,
                "sideConditions": side_conds,
                "party": party,
            })
        })
        .collect();
    json!({
        "turn": battle.turn,
        "weather": weather,
        "weatherDuration": battle.field.weather_state.duration,
        "sides": sides,
    })
}

fn eval_replay_scenes_inner(spec_json: &str) -> Result<Value, String> {
    let a = assets();
    let prep = prepare_replay(spec_json)?;
    let mut battle = prep.init_battle(&a.dex)?;
    let mut renderer = CastleLogRenderer::new(prep.p1_name.clone(), prep.p2_name.clone());
    let mut prev_log_len = 0usize;
    let mut scenes: Vec<Value> = Vec::new();
    let mut p1_selection: Option<Vec<u8>> = None;
    let mut p2_selection: Option<Vec<u8>> = None;

    let n_rounds = prep.round_count();
    let mut last_executed_turn: u16 = 0;
    for r in 0..n_rounds {
        if battle.outcome().is_some() {
            return Err(format!(
                "対戦終了後に余分な行動ラウンド（round {r}）が含まれています。"
            ));
        }
        let needs = [
            !battle.legal_choices(&a.dex, 0).is_empty(),
            !battle.legal_choices(&a.dex, 1).is_empty(),
        ];
        let is_preview = battle.request_state == nc2000_engine::state::RequestState::TeamPreview;
        let state_before = eval_battle_state_json(&battle, &a.dex, &a.i18n);
        let turn_before = battle.turn;
        if !is_preview {
            last_executed_turn = last_executed_turn.max(turn_before);
        }
        let choices = prep.resolve_round(&a.dex, &mut battle, r)?;
        if let Some(SearchChoice::Team(slots)) = choices[0] {
            p1_selection = Some(slots.into_iter().filter(|&x| x != 0).collect());
        }
        if let Some(SearchChoice::Team(slots)) = choices[1] {
            p2_selection = Some(slots.into_iter().filter(|&x| x != 0).collect());
        }
        let played = [
            choices[0].map(|c| c.to_input(&a.dex)),
            choices[1].map(|c| c.to_input(&a.dex)),
        ];
        battle
            .apply_choices(&a.dex, choices)
            .map_err(|e| format!("ラウンド {r} の再生に失敗しました: {e:?}"))?;
        let raw_slice: Vec<String> = battle.log[prev_log_len..].to_vec();
        prev_log_len = battle.log.len();
        let turn_html = renderer.consume_new_lines(&battle.log, &a.dex, &a.i18n);
        scenes.push(json!({
            "round": r,
            "turn": turn_before,
            "isPreview": is_preview,
            "needsChoice": needs,
            "played": played,
            "state": state_before,
            "turnLogHtml": turn_html,
            "rawLogSlice": raw_slice,
        }));
    }

    let final_state = eval_battle_state_json(&battle, &a.dex, &a.i18n);
    let outcome = battle.outcome().map(|o| match o {
        Outcome::P1Win => "p1",
        Outcome::P2Win => "p2",
        Outcome::Tie => "tie",
    });
    let completed_turns = if outcome.is_some() {
        battle.turn
    } else {
        last_executed_turn
    };

    let roster_view = |sets: &[PokemonSet]| -> Vec<Value> {
        sets.iter()
            .map(|s| {
                let sp_key = toid(&s.species);
                let it_key = toid(&s.item);
                let moves: Vec<Value> = s
                    .moves
                    .iter()
                    .map(|m| {
                        let mk = toid(m);
                        json!({ "id": mk, "jp": jp_move(&a.i18n, &a.dex, &mk) })
                    })
                    .collect();
                let item_jp = if it_key.is_empty() {
                    String::new()
                } else {
                    jp_item(&a.i18n, &a.dex, &it_key)
                };
                json!({
                    "species": s.species,
                    "speciesId": sp_key,
                    "speciesJp": jp_species(&a.i18n, &a.dex, &sp_key),
                    "level": s.level,
                    "item": s.item,
                    "itemJp": item_jp,
                    "moves": moves,
                })
            })
            .collect()
    };

    let mut full_renderer = CastleLogRenderer::new(prep.p1_name.clone(), prep.p2_name.clone());
    let full_castle_html = full_renderer.consume_new_lines(&battle.log, &a.dex, &a.i18n);

    Ok(json!({
        "meta": {
            "turns": completed_turns,
            "outcome": outcome,
            "playerSide": prep.player_side,
            "kifu": prep.kifu,
            "p1Name": prep.p1_name,
            "p2Name": prep.p2_name,
            "p1Roster": roster_view(&prep.p1_sets),
            "p2Roster": roster_view(&prep.p2_sets),
            "p1Selection": p1_selection,
            "p2Selection": p2_selection,
        },
        "scenes": scenes,
        "finalState": final_state,
        "fullLog": battle.log,
        "fullCastleLogHtml": full_castle_html,
    }))
}

/// Replay a recorded evaluation match or `NC2-...` kifu code into per-round decision scenes.
#[wasm_bindgen]
pub fn eval_replay_scenes(spec_json: String) -> Result<String, JsValue> {
    eval_replay_scenes_inner(&spec_json)
        .map(|v| v.to_string())
        .map_err(|e| JsValue::from_str(&e))
}

enum EvalAnalyzerBackend {
    CastlePreview {
        bot: BeliefDagBot,
        session: PreviewSliceSession,
        own_preview_req_pos: [usize; 6],
        opp_preview_req_pos: [usize; 6],
    },
    CastleBattle {
        bot: BeliefDagBot,
        session: IsDuctRootDoSession,
        battle: Battle,
        own_team: OwnTeamState,
        active_pi: usize,
        own_party_req_pos: [usize; 3],
        legal_strings: Vec<String>,
        target_iters: u32,
    },
    Legacy {
        agent: ProtocolAgent,
        target_iters: u32,
    },
}

fn castle_status_str(st: CastleStatus) -> &'static str {
    match st {
        CastleStatus::None => "",
        CastleStatus::Brn => "brn",
        CastleStatus::Par => "par",
        CastleStatus::Slp => "slp",
        CastleStatus::Frz => "frz",
        CastleStatus::Psn => "psn",
        CastleStatus::Tox => "tox",
        CastleStatus::Fnt => "fnt",
    }
}

fn castle_action_to_showdown(
    act: CastleAction,
    own_team: &OwnTeamState,
    active_pi: usize,
    own_party_req_pos: [usize; 3],
    legal_strings: &[String],
) -> String {
    if act.is_switch() {
        let target_pi = act.switch_target();
        if target_pi < 3 {
            let pos = own_party_req_pos[target_pi];
            return format!("switch {pos}");
        }
    }
    if act == CastleAction::FIGHT {
        if let Some(found) = legal_strings
            .iter()
            .find(|s| s.eq_ignore_ascii_case("move struggle"))
        {
            return found.clone();
        }
        return "move struggle".to_string();
    }
    if act.0 < 4 && active_pi < 3 {
        let mon = own_team.roster[own_team.picked[active_pi]];
        let mid = mon.moves[act.0 as usize];
        if mid != MOVE_NONE {
            if let Some(&key) = MOVE_KEYS.get(mid as usize) {
                if !key.is_empty() {
                    return format!("move {key}");
                }
            }
        }
    }
    legal_strings
        .first()
        .cloned()
        .unwrap_or_else(|| "move struggle".to_string())
}

fn castle_action_row_json(
    act: CastleAction,
    own_team: &OwnTeamState,
    active_pi: usize,
    own_party_req_pos: [usize; 3],
    legal_strings: &[String],
) -> Value {
    let input = castle_action_to_showdown(
        act,
        own_team,
        active_pi,
        own_party_req_pos,
        legal_strings,
    );
    if act.is_switch() {
        let target_pi = act.switch_target();
        let pos = own_party_req_pos.get(target_pi).copied().unwrap_or(target_pi + 1);
        let sp = own_team
            .picked
            .get(target_pi)
            .and_then(|&r| own_team.roster.get(r))
            .and_then(|m| SPECIES_KEYS.get(m.species as usize))
            .copied()
            .filter(|s| !s.is_empty());
        json!({
            "input": input,
            "kind": "switch",
            "pos": pos,
            "species": sp,
        })
    } else if let Some(mv) = input.strip_prefix("move ") {
        json!({
            "input": input,
            "kind": "move",
            "move": mv,
        })
    } else {
        json!({ "input": input, "kind": "pass" })
    }
}

fn castle_battle_damage_table(
    battle: &Battle,
    dex: &Dex,
    side: usize,
    open_info: bool,
    bot: &BeliefDagBot,
    top_info: &gen2_castle_engine::BattleStatic,
    top_state: &gen2_castle_engine::BattleState,
    top_opp_picked: [usize; 3],
) -> Value {
    if open_info {
        return nc2000_bot::analysis::damage_table(battle, dex, side, None);
    }
    // Blind mode: impute the opponent active mon's moves from `gen2-castle-bot`'s top belief
    // world while tagging each move with whether `Observer` has actually seen it publicly.
    let opp = 1 - side;
    let mut b = battle.clone();
    b.set_log_enabled(false);
    let opp_act_pi = top_state.active_idx(opp);
    let imputed = top_info.mon(opp, opp_act_pi);
    let opp_r_slot = top_opp_picked[opp_act_pi];
    let revealed_ids: Vec<u8> = bot
        .observer()
        .opp()
        .roster
        .get(opp_r_slot)
        .map(|m| m.revealed_moves[..m.n_revealed_moves as usize].to_vec())
        .unwrap_or_default();

    if let Some(opp_id) = b.active_id(opp) {
        let mut slots = nc2000_engine::state::MoveSlots::default();
        for &mid in &imputed.moves {
            if mid == MOVE_NONE || slots.len() >= 4 {
                continue;
            }
            if let Some(&key) = MOVE_KEYS.get(mid as usize) {
                if let Some(dex_mid) = dex.moves.id(key) {
                    let ms = dex.move_static(dex_mid);
                    let pp = if ms.no_pp_boosts {
                        ms.pp
                    } else {
                        ms.pp * 8 / 5
                    };
                    slots.push(nc2000_engine::state::MoveSlot {
                        id: dex_mid,
                        pp,
                        maxpp: pp,
                        disabled: false,
                        used: false,
                        shared: true,
                    });
                }
            }
        }
        if !slots.is_empty() {
            b.poke_mut(opp_id).move_slots = slots;
        }
    }

    let mut tbl = nc2000_bot::analysis::damage_table(&b, dex, side, None);
    if let Some(theirs) = tbl.get_mut("theirs").and_then(Value::as_array_mut) {
        for row in theirs.iter_mut() {
            let mv_key = row.get("move").and_then(Value::as_str).unwrap_or("");
            let cid = move_from_name(mv_key);
            let is_rev = cid.is_some_and(|id| revealed_ids.contains(&id));
            if let Some(obj) = row.as_object_mut() {
                obj.insert("revealed".into(), json!(is_rev));
            }
        }
    }
    tbl
}

fn castle_principal_line_json(
    snap: &gen2_castle_bot::RootAnalysisSnapshot,
    bot: &BeliefDagBot,
    side: usize,
    line_plies: usize,
    line_seed: u64,
    root_iters: u32,
) -> Value {
    if line_plies == 0 {
        return Value::Null;
    }
    let opp = side ^ 1;
    let info = snap.top_world_info;
    let mut st = snap.top_world_state;
    let obs_opp = bot.observer().opp();

    let assumed: Vec<Value> = (0..3)
        .map(|pi| {
            let mon = info.mon(opp, pi);
            let r_slot = snap.top_opp_picked[pi];
            let sp = SPECIES_KEYS
                .get(mon.species as usize)
                .copied()
                .unwrap_or("");
            let moves: Vec<&str> = mon
                .moves
                .iter()
                .copied()
                .filter(|&m| m != MOVE_NONE)
                .filter_map(|m| MOVE_KEYS.get(m as usize).copied())
                .filter(|s| !s.is_empty())
                .collect();
            let appeared = obs_opp
                .roster
                .get(r_slot)
                .is_some_and(|m| m.appeared);
            json!({
                "slot": r_slot,
                "species": sp,
                "moves": moves,
                "appeared": appeared,
            })
        })
        .collect();

    let ply_iters = (root_iters / 10).clamp(200, 3_000);
    let ply_cfg = IsDuctConfig {
        iterations: ply_iters,
        ucb_c: 0.40,
        max_tt_nodes: (ply_iters as usize * 2).clamp(4_096, 65_536),
        leaf_kind: LeafKind::CfV8,
        hp_buckets: 16,
        use_interior_puct: true,
        use_root_bayes_lp: true,
        delegate_1v1_to_dag: true,
        use_root_do: false,
        use_endgame_root: true,
        ..IsDuctConfig::default()
    };

    let format_act = |act: CastleAction, actor: usize, cur_st: &gen2_castle_engine::BattleState| -> (String, Option<String>) {
        if act.is_switch() {
            let tpi = act.switch_target().min(2);
            let sp = SPECIES_KEYS
                .get(info.mon(actor, tpi).species as usize)
                .copied()
                .unwrap_or("")
                .to_string();
            (format!("switch {}", tpi + 1), Some(sp))
        } else if act == CastleAction::FIGHT {
            ("move struggle".to_string(), None)
        } else {
            let ap = cur_st.active_idx(actor);
            let mid = info.mon(actor, ap).moves[(act.0 as usize).min(3)];
            let mk = MOVE_KEYS
                .get(mid as usize)
                .copied()
                .filter(|s| !s.is_empty())
                .unwrap_or("struggle");
            (format!("move {mk}"), None)
        }
    };

    let mut rng = CastleFastRng::new(line_seed ^ 0xA24B_AED4_963E_E407);
    let mut steps = Vec::new();
    for ply in 0..line_plies {
        if st.winner() != CastleWinner::Ongoing {
            break;
        }
        let p_seed = line_seed.wrapping_add((ply as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mine_act = if ply == 0 {
            snap.result.chosen_action
        } else {
            search_open_is_duct(&st, &info, side, &ply_cfg, p_seed).chosen_action
        };
        let opp_res = search_open_is_duct(&st, &info, opp, &ply_cfg, p_seed ^ 0x5555_AAAA);
        let opp_act = opp_res.chosen_action;

        let (mine_str, mine_target) = format_act(mine_act, side, &st);
        let (opp_str, opp_target) = format_act(opp_act, opp, &st);

        let before = st;
        let acts = if side == 0 {
            [mine_act, opp_act]
        } else {
            [opp_act, mine_act]
        };
        step_noop(&mut st, &info, acts, &mut rng);

        let mut effects = Vec::new();
        for s in 0..2 {
            let active_after = st.active_idx(s);
            let active_before = before.active_idx(s);
            for pi in 0..3 {
                let mb = before.mons[s][pi];
                let ma = st.mons[s][pi];
                let switched_in = pi == active_after && active_after != active_before;
                if mb.hp() != ma.hp() || mb.status() != ma.status() || switched_in {
                    let mstat = info.mon(s, pi);
                    let sp = SPECIES_KEYS
                        .get(mstat.species as usize)
                        .copied()
                        .unwrap_or("");
                    effects.push(json!({
                        "side": s,
                        "mine": s == side,
                        "species": sp,
                        "hpBefore": mb.hp(),
                        "hpAfter": ma.hp(),
                        "maxhp": mstat.max_hp(),
                        "statusBefore": castle_status_str(mb.status()),
                        "statusAfter": castle_status_str(ma.status()),
                        "active": pi == active_after,
                        "switchedIn": switched_in,
                    }));
                }
            }
        }

        let outcome = match st.winner() {
            CastleWinner::Ongoing => Value::Null,
            CastleWinner::P1 => json!("p1"),
            CastleWinner::P2 => json!("p2"),
            CastleWinner::Tie => json!("tie"),
        };

        steps.push(json!({
            "mine": mine_str,
            "theirs": opp_str,
            "mineTarget": mine_target,
            "theirsTarget": opp_target,
            "iterations": if ply == 0 { root_iters } else { ply_iters },
            "prob": 1.0,
            "effects": effects,
            "outcome": outcome,
        }));
    }

    json!({
        "assumed": assumed,
        "steps": steps,
    })
}

/// Steppable position analyzer producing `nc2000-analysis-v1` reports powered by
/// `gen2-castle-bot` (`policy-v14`, `CfV8/V9_G`) for standard 3-of-6 Castle positions,
/// with automatic `ProtocolAgent` fallback for non-6-mon fixtures or out-of-scope moves.
#[wasm_bindgen]
pub struct EvalAnalyzer {
    backend: EvalAnalyzerBackend,
    done: bool,
    open_info: bool,
    side: usize,
    round: usize,
    turn: u16,
}

impl EvalAnalyzer {
    fn new_inner(
        spec_json: &str,
        target_round: usize,
        side: usize,
        open_info: bool,
        iterations: u32,
        seed_word: u32,
    ) -> Result<Self, String> {
        if side > 1 {
            return Err("side は 0 または 1 を指定してください。".into());
        }
        let a = assets();
        let prep = prepare_replay(spec_json)?;
        let n_rounds = prep.round_count();
        if target_round >= n_rounds {
            return Err(format!("対象ラウンド {target_round} が範囲外です（全{n_rounds}ラウンド）。"));
        }

        let mut battle = prep.init_battle(&a.dex)?;
        let mut channel = PlayerChannel::new(side);
        let effective_iters = iterations.clamp(200, 300_000);
        let seed = (seed_word as u64) ^ 0x517cc1b727220a95;

        let own_sets = if side == 0 {
            prep.p1_sets.clone()
        } else {
            prep.p2_sets.clone()
        };
        let opp_sets = if side == 0 {
            prep.p2_sets.clone()
        } else {
            prep.p1_sets.clone()
        };

        let mut all_frames: Vec<(Vec<String>, Value)> = Vec::with_capacity(target_round + 1);
        for r in 0..target_round {
            let frame = channel.frame(&mut battle, &a.dex)?;
            all_frames.push((frame.lines, frame.request));
            let choices = prep.resolve_round(&a.dex, &mut battle, r)?;
            battle
                .apply_choices(&a.dex, choices)
                .map_err(|e| format!("ラウンド {r} の再生に失敗しました: {e:?}"))?;
        }
        let final_frame = channel.frame(&mut battle, &a.dex)?;
        let turn = battle.turn;
        let legal = battle.legal_choices(&a.dex, side);
        if legal.is_empty() {
            return Err("このラウンドでは指定サイドに行動選択がありません（待機ターンです）。".into());
        }
        let legal_strings: Vec<String> = legal.iter().map(|c| c.to_input(&a.dex)).collect();
        let is_preview = final_frame
            .request
            .get("teamPreview")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || legal_strings
                .first()
                .is_some_and(|s| s.starts_with("team "));

        // Use production `gen2-castle-bot` (`policy-v14`) for standard 3-of-6 Castle games
        // whenever there is a real decision (`legal.len() > 1`) and the game is in scope.
        let can_try_castle = prep.ruleset == Ruleset::castle_free()
            && own_sets.len() == 6
            && opp_sets.len() == 6
            && legal.len() > 1;

        if can_try_castle {
            let duct_cfg = IsDuctConfig {
                iterations: effective_iters,
                ucb_c: 0.40,
                max_tt_nodes: (effective_iters as usize).clamp(72_000, 262_144),
                leaf_kind: LeafKind::CfV8,
                hp_buckets: 16,
                use_interior_puct: true,
                use_root_bayes_lp: true,
                delegate_1v1_to_dag: true,
                use_root_do: false,
                use_endgame_root: true,
                ..IsDuctConfig::default()
            };
            let wb = WorldBuilderConfig {
                k_worlds: 16,
                ..WorldBuilderConfig::default()
            };
            let mut bot = BeliefDagBot::with_is_duct_configs(
                side,
                seed,
                (*a.castle_pool).clone(),
                duct_cfg,
                wb,
            );
            bot.set_exact_hp_feed(true);
            let own_roster_vec: Vec<CastleMonStatic> =
                own_sets.iter().map(castle_mon_from_pokemon_set).collect();
            bot.set_own_roster(&own_roster_vec);

            for (lines, req) in &all_frames {
                for line in lines {
                    bot.push_line(line);
                }
                bot.ingest_request_only(req);
            }
            for line in &final_frame.lines {
                bot.push_line(line);
            }
            bot.ingest_request_only(&final_frame.request);

            if !bot.observer().out_of_scope {
                let own_r: [CastleMonStatic; 6] = [
                    own_roster_vec[0],
                    own_roster_vec[1],
                    own_roster_vec[2],
                    own_roster_vec[3],
                    own_roster_vec[4],
                    own_roster_vec[5],
                ];
                let opp_r_vec: Vec<CastleMonStatic> =
                    opp_sets.iter().map(castle_mon_from_pokemon_set).collect();
                let opp_r: [CastleMonStatic; 6] = [
                    opp_r_vec[0],
                    opp_r_vec[1],
                    opp_r_vec[2],
                    opp_r_vec[3],
                    opp_r_vec[4],
                    opp_r_vec[5],
                ];

                if is_preview {
                    let pcfg = if effective_iters <= 2_000 {
                        PreviewConfig {
                            leaf_kind: LeafKind::CfV8,
                            k_worlds: if open_info { 1 } else { 4 },
                            stage2_top_k: 8,
                            stage2_iters: 0,
                            do_guard_rounds: 0,
                            ..PreviewConfig::default()
                        }
                    } else {
                        PreviewConfig {
                            leaf_kind: LeafKind::CfV8,
                            k_worlds: if open_info { 1 } else { 6 },
                            stage2_top_k: 16,
                            stage2_iters: (effective_iters / 250).clamp(120, 2_400),
                            do_guard_rounds: 2,
                            ..PreviewConfig::default()
                        }
                    };
                    let opp_ws = if open_info {
                        vec![(opp_r, 1.0)]
                    } else {
                        build_preview_opp_rosters_with_rematch(
                            bot.observer(),
                            None,
                            bot.belief_pool(),
                            &own_r,
                            pcfg.k_worlds,
                            &bot.world_builder_cfg().belief_cfg,
                        )
                    };
                    if !opp_ws.is_empty() {
                        let session = PreviewSliceSession::new(&own_r, &opp_ws, &pcfg, seed);
                        let done = session.is_done();
                        let own_preview_req_pos = bot.own_preview_req_pos();
                        return Ok(Self {
                            backend: EvalAnalyzerBackend::CastlePreview {
                                bot,
                                session,
                                own_preview_req_pos,
                                opp_preview_req_pos: [1, 2, 3, 4, 5, 6],
                            },
                            done,
                            open_info,
                            side,
                            round: target_round,
                            turn,
                        });
                    }
                } else if let Some(own_team) = bot.own_team_state() {
                    let opp = side ^ 1;
                    let worlds_opt: Option<WorldSet> = if open_info {
                        if battle.sides[opp].party.len() == 3 {
                            let opp_picked = [
                                battle.sides[opp].party[0] as usize,
                                battle.sides[opp].party[1] as usize,
                                battle.sides[opp].party[2] as usize,
                            ];
                            let opp_mons = [
                                opp_r[opp_picked[0]],
                                opp_r[opp_picked[1]],
                                opp_r[opp_picked[2]],
                            ];
                            let (st, inf) = materialize_world(
                                bot.observer(),
                                &own_team,
                                opp_picked,
                                opp_mons,
                            );
                            Some(WorldSet {
                                particles: vec![WorldParticle {
                                    state: st,
                                    info: inf,
                                    weight: 1.0,
                                    raw_weight: 1.0,
                                    opp_picked,
                                    own_picked: own_team.picked,
                                    threat_mask: 0,
                                }],
                                exact_cartesian: true,
                                legal_picks: 1,
                            })
                        } else {
                            None
                        }
                    } else {
                        let (_bel, ws, _) = build_worlds_from_obs_full(
                            bot.observer(),
                            None,
                            bot.belief_pool(),
                            &own_team,
                            bot.preview_opp_ev(),
                            None,
                            bot.world_builder_cfg(),
                        );
                        (!ws.particles.is_empty()).then_some(ws)
                    };
                    if let Some(worlds) = worlds_opt {
                        let active_pi = worlds.particles[0].state.active_idx(side);
                        let do_cfg = RootDoConfig::for_budget(duct_cfg.iterations);
                        let session =
                            IsDuctRootDoSession::new(&worlds, side, &duct_cfg, seed, do_cfg);
                        let done = session.is_done();
                        let own_party_req_pos = bot.own_party_req_pos();
                        return Ok(Self {
                            backend: EvalAnalyzerBackend::CastleBattle {
                                bot,
                                session,
                                battle,
                                own_team,
                                active_pi,
                                own_party_req_pos,
                                legal_strings,
                                target_iters: effective_iters,
                            },
                            done,
                            open_info,
                            side,
                            round: target_round,
                            turn,
                        });
                    }
                }
            }
        }

        // Legacy fallback for non-6-mon fixtures, single forced actions, non-castle-free rulesets,
        // or out-of-scope moves.
        let rm_cfg = RmConfig {
            c: a.prod_search_c,
            iterations: effective_iters,
            ..RmConfig::default()
        };
        let mut agent = ProtocolAgent::new_with_ruleset(
            &a.dex,
            side,
            (*a.meta_pool).clone(),
            rm_cfg,
            seed,
            prep.ruleset,
        );
        agent.set_own_team(own_sets);
        if open_info {
            agent.pin_opponent_from_sets(&a.dex, opp_sets)?;
        }
        for (lines, _) in &all_frames {
            for line in lines {
                agent.push_line(&a.dex, line);
            }
        }
        for line in &final_frame.lines {
            agent.push_line(&a.dex, line);
        }
        let req_str = final_frame.request.to_string();
        let needs_decision = agent.on_request(&a.dex, &req_str)?;
        if !needs_decision {
            return Err("このラウンドでは指定サイドに行動選択がありません（待機ターンです）。".into());
        }
        let done = agent.search().is_none();

        Ok(Self {
            backend: EvalAnalyzerBackend::Legacy {
                agent,
                target_iters: effective_iters,
            },
            done,
            open_info,
            side,
            round: target_round,
            turn,
        })
    }

    fn step_inner(&mut self, slice_iters: u32) -> Result<Value, String> {
        let a = assets();
        let (iterations, target) = match &mut self.backend {
            EvalAnalyzerBackend::CastlePreview { session, .. } => {
                if !self.done {
                    session.step(slice_iters.max(1));
                    if session.is_done() {
                        self.done = true;
                    }
                }
                (session.sims_done(), session.target_sims())
            }
            EvalAnalyzerBackend::CastleBattle {
                session,
                target_iters,
                ..
            } => {
                if !self.done {
                    session.step(slice_iters.max(1));
                    if session.is_done() {
                        self.done = true;
                    }
                }
                (session.iterations(), *target_iters)
            }
            EvalAnalyzerBackend::Legacy {
                agent,
                target_iters,
            } => {
                if !self.done {
                    let cur = agent.iterations();
                    let rem = target_iters.saturating_sub(cur);
                    if rem == 0 {
                        self.done = true;
                    } else {
                        let n = slice_iters.max(1).min(rem);
                        let after = agent.step(&a.dex, n)?;
                        if after >= *target_iters || after == cur {
                            self.done = true;
                        }
                    }
                }
                (agent.iterations(), *target_iters)
            }
        };
        Ok(json!({
            "done": self.done,
            "iterations": iterations,
            "target": target,
            "turn": self.turn,
            "round": self.round,
            "side": self.side,
            "openInfo": self.open_info,
        }))
    }

    fn report_castle_preview(
        &self,
        bot: &BeliefDagBot,
        session: &PreviewSliceSession,
        own_preview_req_pos: &[usize; 6],
        opp_preview_req_pos: &[usize; 6],
    ) -> Value {
        let Some(sol) = session.solution() else {
            return json!({"schema": nc2000_bot::analysis::SCHEMA, "error": "preview search incomplete"});
        };
        let m = sol.own_configs.len();
        let n = sol.opp_configs.len();
        let mat = session.weighted_payoff_matrix();
        let total_sims = sol.stage2_sims.max(1) as f64;

        let mut row_order: Vec<usize> = (0..m).collect();
        row_order.sort_by(|&a, &b| {
            sol.own_strat[b]
                .total_cmp(&sol.own_strat[a])
                .then_with(|| sol.play_strat[b].total_cmp(&sol.play_strat[a]))
        });
        row_order.truncate(16);

        let mut col_order: Vec<usize> = (0..n).collect();
        col_order.sort_by(|&a, &b| sol.opp_strat[b].total_cmp(&sol.opp_strat[a]));
        col_order.truncate(16);

        let col_sum: f64 = col_order.iter().map(|&j| sol.opp_strat[j].max(0.0)).sum();
        let mix_theirs: Vec<f64> = if col_sum > 1e-12 {
            col_order
                .iter()
                .map(|&j| sol.opp_strat[j].max(0.0) / col_sum)
                .collect()
        } else if !col_order.is_empty() {
            vec![1.0 / col_order.len() as f64; col_order.len()]
        } else {
            Vec::new()
        };

        let format_team = |picked: [usize; 3], req_pos: &[usize; 6]| -> (String, [u8; 3]) {
            let s0 = req_pos[picked[0]] as u8;
            let s1 = req_pos[picked[1]] as u8;
            let s2 = req_pos[picked[2]] as u8;
            (format!("team {s0}, {s1}, {s2}"), [s0, s1, s2])
        };

        let actions: Vec<Value> = row_order
            .iter()
            .map(|&i| {
                let (input, slots) = format_team(sol.own_configs[i].picked, own_preview_req_pos);
                let frac = sol.own_strat[i].max(0.0);
                let eq: f64 = col_order
                    .iter()
                    .enumerate()
                    .map(|(ci, &j)| mat[i * n + j] * mix_theirs[ci])
                    .sum::<f64>()
                    .clamp(0.0, 1.0);
                let worst = col_order
                    .iter()
                    .map(|&j| mat[i * n + j])
                    .fold(f64::INFINITY, f64::min);
                json!({
                    "input": input,
                    "kind": "team",
                    "slots": slots,
                    "visits": (frac * total_sims).round() as u32,
                    "mean": eq,
                    "frac": frac,
                    "equity": eq,
                    "worst": if worst.is_finite() { Some(worst.clamp(0.0, 1.0)) } else { None },
                    "mix": sol.play_strat[i],
                    "dominated": false,
                    "reason": Value::Null,
                })
            })
            .collect();

        let cols: Vec<Value> = col_order
            .iter()
            .map(|&j| {
                let (input, slots) = format_team(sol.opp_configs[j].picked, opp_preview_req_pos);
                json!({
                    "input": input,
                    "kind": "team",
                    "slots": slots,
                    "available": 1.0,
                })
            })
            .collect();

        let cell_n = (sol.stage2_sims / ((m.max(1) * n.max(1)) as u64)).max(1) as u32;
        let cells: Vec<Value> = row_order
            .iter()
            .map(|&i| {
                Value::Array(
                    col_order
                        .iter()
                        .map(|&j| json!({"n": cell_n, "mean": mat[i * n + j].clamp(0.0, 1.0)}))
                        .collect(),
                )
            })
            .collect();

        let (best_input, _) = format_team(sol.chosen_pick.picked, own_preview_req_pos);
        json!({
            "schema": nc2000_bot::analysis::SCHEMA,
            "side": self.side,
            "turn": self.turn,
            "iterations": sol.stage2_sims.max(1) as u32,
            "preview": true,
            "belief": bot.belief_info_json(),
            "actions": actions,
            "equilibrium": {
                "value": sol.value.clamp(0.0, 1.0),
                "theirs": mix_theirs,
            },
            "matrix": {
                "cols": cols,
                "cells": cells,
            },
            "damage": { "mine": [], "theirs": [] },
            "line": Value::Null,
            "openInfo": self.open_info,
            "round": self.round,
            "best": best_input,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn report_castle_battle(
        &self,
        bot: &BeliefDagBot,
        session: &IsDuctRootDoSession,
        battle: &Battle,
        own_team: &OwnTeamState,
        active_pi: usize,
        own_party_req_pos: [usize; 3],
        legal_strings: &[String],
        line_plies: usize,
        line_seed: u32,
    ) -> Value {
        let a = assets();
        let snap = session.root_analysis_snapshot();
        let rows = snap.own_actions.len();
        let total_visits: u32 = snap.own_visits.iter().sum();

        let mut order: Vec<usize> = (0..rows).collect();
        order.sort_by(|&i, &j| {
            snap.own_visits[j]
                .cmp(&snap.own_visits[i])
                .then_with(|| snap.own_means[j].total_cmp(&snap.own_means[i]))
        });

        let ncols_all = snap.opp_cols.len();
        let ordered_cells: Vec<Vec<Option<(u32, f64)>>> = order
            .iter()
            .map(|&r| snap.cells[r].clone())
            .collect();

        // Solve equilibrium over displayed columns with sufficient evidence (min cell >= 20, or >= 1 fallback).
        const MIN_CELL: u32 = 20;
        let thick = |c: Option<(u32, f64)>| c.filter(|(n, _)| *n >= MIN_CELL).map(|(_, m)| m);
        let mut keep: Vec<usize> = (0..ncols_all)
            .filter(|&c| ordered_cells.iter().any(|row| thick(row[c]).is_some()))
            .collect();
        let use_min_cell = !keep.is_empty();
        if !use_min_cell {
            keep = (0..ncols_all)
                .filter(|&c| ordered_cells.iter().any(|row| row[c].is_some()))
                .collect();
        }
        let cell_val = |c: Option<(u32, f64)>| {
            if use_min_cell {
                thick(c)
            } else {
                c.map(|(_, m)| m)
            }
        };

        let (eq_val, equity_vec, worst_vec, mix_mine, mix_theirs): (
            Option<f64>,
            Vec<Option<f64>>,
            Vec<Option<f64>>,
            Vec<f64>,
            Option<Vec<f64>>,
        ) = if rows == 0 || keep.is_empty() {
            let eqs: Vec<Option<f64>> = order
                .iter()
                .map(|&i| (snap.own_visits[i] > 0).then_some(snap.own_means[i]))
                .collect();
            let mut mm = vec![0.0; rows];
            if !mm.is_empty() {
                mm[0] = 1.0;
            }
            let v = if total_visits > 0 {
                Some(snap.result.value.clamp(0.0, 1.0))
            } else {
                None
            };
            (v, eqs, vec![None; rows], mm, None)
        } else {
            let ncols = keep.len();
            let mut flat = vec![0.0f64; rows * ncols];
            for r in 0..rows {
                let fb = snap.own_means[order[r]].clamp(0.0, 1.0);
                for (c, &col) in keep.iter().enumerate() {
                    flat[r * ncols + c] = cell_val(ordered_cells[r][col]).unwrap_or(fb);
                }
            }
            let sol = nc2000_bot::exact::solve_matrix_full(&flat, rows, ncols);
            let normalize = |v: &[f64]| -> Vec<f64> {
                let clamped: Vec<f64> = v
                    .iter()
                    .map(|&p| if p.is_finite() && p > 0.0 { p } else { 0.0 })
                    .collect();
                let s: f64 = clamped.iter().sum();
                if s > 0.0 {
                    clamped.into_iter().map(|p| p / s).collect()
                } else {
                    vec![1.0 / v.len().max(1) as f64; v.len()]
                }
            };
            let x = normalize(&sol.x);
            let y_kept = normalize(&sol.y);
            let eqs: Vec<Option<f64>> = (0..rows)
                .map(|r| {
                    Some(
                        (0..ncols)
                            .map(|c| flat[r * ncols + c] * y_kept[c])
                            .sum::<f64>()
                            .clamp(0.0, 1.0),
                    )
                })
                .collect();
            let val: f64 = (0..rows)
                .map(|r| eqs[r].unwrap_or(0.0) * x[r])
                .sum::<f64>()
                .clamp(0.0, 1.0);
            let worsts: Vec<Option<f64>> = (0..rows)
                .map(|r| {
                    keep.iter().any(|&c| cell_val(ordered_cells[r][c]).is_some()).then(|| {
                        (0..ncols)
                            .map(|c| flat[r * ncols + c])
                            .fold(f64::INFINITY, f64::min)
                            .clamp(0.0, 1.0)
                    })
                })
                .collect();
            let mut mt = vec![0.0; ncols_all];
            for (c, &col) in keep.iter().enumerate() {
                mt[col] = y_kept[c];
            }
            (Some(val), eqs, worsts, x, Some(mt))
        };

        let actions: Vec<Value> = order
            .iter()
            .enumerate()
            .map(|(rank, &i)| {
                let mut row = castle_action_row_json(
                    snap.own_actions[i],
                    own_team,
                    active_pi,
                    own_party_req_pos,
                    legal_strings,
                );
                let vi = snap.own_visits[i];
                row["visits"] = json!(vi);
                row["mean"] = json!(if vi > 0 { Some(snap.own_means[i]) } else { None::<f64> });
                row["frac"] = json!(if total_visits > 0 {
                    f64::from(vi) / f64::from(total_visits)
                } else if rows == 0 {
                    0.0
                } else {
                    1.0 / rows as f64
                });
                row["equity"] = json!(equity_vec.get(rank).copied().flatten());
                row["worst"] = json!(worst_vec.get(rank).copied().flatten());
                row["mix"] = json!(mix_mine.get(rank).copied());
                row["dominated"] = json!(false);
                row["reason"] = Value::Null;
                row
            })
            .collect();

        let obs_opp = bot.observer().opp();
        let cols: Vec<Value> = snap
            .opp_cols
            .iter()
            .map(|c| {
                if let Some(r_slot) = c.switch_roster_slot {
                    let known = self.open_info
                        || obs_opp
                            .roster
                            .get(r_slot)
                            .is_some_and(|m| m.appeared);
                    let sp = known
                        .then(|| {
                            obs_opp
                                .roster
                                .get(r_slot)
                                .and_then(|m| SPECIES_KEYS.get(m.species as usize))
                                .copied()
                                .filter(|s| !s.is_empty())
                        })
                        .flatten();
                    let pos = snap
                        .top_opp_picked
                        .iter()
                        .position(|&s| s == r_slot)
                        .map(|p| p + 1)
                        .unwrap_or(r_slot + 1);
                    json!({
                        "input": format!("switch {pos}"),
                        "kind": "switch",
                        "pos": pos,
                        "species": sp,
                        "available": c.available,
                    })
                } else {
                    let mk = c
                        .move_id
                        .and_then(|id| {
                            if id == MOVE_STRUGGLE {
                                Some("struggle")
                            } else {
                                MOVE_KEYS.get(id as usize).copied()
                            }
                        })
                        .filter(|s| !s.is_empty())
                        .unwrap_or("struggle");
                    json!({
                        "input": format!("move {mk}"),
                        "kind": "move",
                        "move": mk,
                        "available": c.available,
                    })
                }
            })
            .collect();

        let cells: Vec<Value> = ordered_cells
            .iter()
            .map(|row| {
                Value::Array(
                    row.iter()
                        .map(|c| match c {
                            Some((n, mean)) => json!({"n": n, "mean": mean}),
                            None => Value::Null,
                        })
                        .collect(),
                )
            })
            .collect();

        let damage = castle_battle_damage_table(
            battle,
            &a.dex,
            self.side,
            self.open_info,
            bot,
            &snap.top_world_info,
            &snap.top_world_state,
            snap.top_opp_picked,
        );
        let line = castle_principal_line_json(
            &snap,
            bot,
            self.side,
            line_plies,
            line_seed as u64,
            snap.iterations,
        );
        let best = castle_action_to_showdown(
            snap.result.chosen_action,
            own_team,
            active_pi,
            own_party_req_pos,
            legal_strings,
        );

        json!({
            "schema": nc2000_bot::analysis::SCHEMA,
            "side": self.side,
            "turn": self.turn,
            "iterations": snap.iterations,
            "preview": false,
            "belief": bot.belief_info_json(),
            "actions": actions,
            "equilibrium": {
                "value": eq_val,
                "theirs": mix_theirs,
            },
            "matrix": {
                "cols": cols,
                "cells": cells,
            },
            "damage": damage,
            "line": line,
            "openInfo": self.open_info,
            "round": self.round,
            "best": best,
        })
    }

    fn report_inner(&self, line_plies: usize, line_seed: u32) -> Value {
        let a = assets();
        match &self.backend {
            EvalAnalyzerBackend::CastlePreview {
                bot,
                session,
                own_preview_req_pos,
                opp_preview_req_pos,
            } => self.report_castle_preview(bot, session, own_preview_req_pos, opp_preview_req_pos),
            EvalAnalyzerBackend::CastleBattle {
                bot,
                session,
                battle,
                own_team,
                active_pi,
                own_party_req_pos,
                legal_strings,
                ..
            } => self.report_castle_battle(
                bot,
                session,
                battle,
                own_team,
                *active_pi,
                *own_party_req_pos,
                legal_strings,
                line_plies.min(10),
                line_seed,
            ),
            EvalAnalyzerBackend::Legacy { agent, .. } => {
                let mut rep = nc2000_bot::analysis::report(
                    agent,
                    &a.dex,
                    line_plies.min(10),
                    line_seed as u64,
                );
                if let Some(obj) = rep.as_object_mut() {
                    obj.insert("openInfo".into(), json!(self.open_info));
                    obj.insert("round".into(), json!(self.round));
                    obj.insert(
                        "best".into(),
                        json!(agent
                            .search()
                            .and_then(|s| s.best())
                            .map(|c| c.to_input(&a.dex))),
                    );
                }
                rep
            }
        }
    }
}

#[wasm_bindgen]
impl EvalAnalyzer {
    #[wasm_bindgen(constructor)]
    pub fn new(
        spec_json: String,
        target_round: usize,
        side: usize,
        open_info: bool,
        iterations: u32,
        seed_word: u32,
    ) -> Result<EvalAnalyzer, JsValue> {
        Self::new_inner(&spec_json, target_round, side, open_info, iterations, seed_word)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn step(&mut self, slice_iters: u32) -> Result<String, JsValue> {
        self.step_inner(slice_iters)
            .map(|v| v.to_string())
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn report(&self, line_plies: usize, line_seed: u32) -> String {
        self.report_inner(line_plies, line_seed).to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_player_mons() -> Vec<JsMonSpec> {
        vec![
            JsMonSpec {
                species_id: "snorlax".into(),
                level: 55,
                item_id: "leftovers".into(),
                moves: vec!["doubleedge".into(), "curse".into(), "rest".into(), "sleeptalk".into()],
                ppups: vec![3, 3, 3, 3],
                ko: "FFFF".into(),
                dos: vec![63, 63, 63, 63, 63],
            },
            JsMonSpec {
                species_id: "zapdos".into(),
                level: 50,
                item_id: "mintberry".into(),
                moves: vec!["thunderbolt".into(), "hiddenpower".into(), "whirlwind".into(), "rest".into()],
                ppups: vec![3, 3, 3, 3],
                ko: "FDFF".into(),
                dos: vec![63, 63, 63, 63, 63],
            },
            JsMonSpec {
                species_id: "cloyster".into(),
                level: 50,
                item_id: "goldberry".into(),
                moves: vec!["icebeam".into(), "spikes".into(), "reflect".into(), "explosion".into()],
                ppups: vec![3, 3, 3, 3],
                ko: "FFFF".into(),
                dos: vec![63, 63, 63, 63, 63],
            },
            JsMonSpec {
                species_id: "gengar".into(),
                level: 50,
                item_id: "berryjuice".into(),
                moves: vec!["thunderbolt".into(), "icepunch".into(), "destinybond".into(), "explosion".into()],
                ppups: vec![3, 3, 3, 3],
                ko: "FFFF".into(),
                dos: vec![63, 63, 63, 63, 63],
            },
            JsMonSpec {
                species_id: "starmie".into(),
                level: 50,
                item_id: "miracleberry".into(),
                moves: vec!["surf".into(), "psychic".into(), "thunderwave".into(), "recover".into()],
                ppups: vec![3, 3, 3, 3],
                ko: "FFFF".into(),
                dos: vec![63, 63, 63, 63, 63],
            },
            JsMonSpec {
                species_id: "steelix".into(),
                level: 50,
                item_id: "polkadotbow".into(),
                moves: vec!["earthquake".into(), "roar".into(), "toxic".into(), "explosion".into()],
                ppups: vec![3, 3, 3, 3],
                ko: "FFFF".into(),
                dos: vec![63, 63, 63, 63, 63],
            },
        ]
    }

    #[test]
    fn full_castle_free_match_runs_with_blind_agent() {
        let mut core = RefugeCore::new(
            "NC2000Bot".into(),
            "テスト".into(),
            sample_player_mons(),
            0x1234_5678_9abc_def0,
            250,
            250,
        )
        .expect("core init");

        let pre = core.snapshot_json();
        assert_eq!(pre["phase"], "PREVIEW");
        assert_eq!(pre["botRoster"].as_array().unwrap().len(), 6);

        let mut snap = core.select_teams(1, 2, 3).expect("select_teams");
        assert_eq!(snap["phase"], "INPUT");
        assert!(snap["lastTurnHtml"].as_str().unwrap().contains("繰り出した！"));

        for _ in 0..8 {
            if snap["phase"] == "FINISHED" {
                break;
            }
            let opt = snap["options"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["disabled"] == false)
                .expect("at least one playable option")["value"]
                .as_str()
                .unwrap()
                .to_string();
            snap = core.submit_option(&opt).expect("submit_option");
        }
        assert!(snap["turn"].as_u64().unwrap() >= 1);
        assert!(!snap["turnLogs"].as_array().unwrap().is_empty());
    }

    #[test]
    fn rematch_belief_activates_on_same_shell_and_skips_different_shell() {
        let team_a = sample_player_mons();
        let mut core1 = RefugeCore::new(
            "AlphaRed".into(),
            "テスト".into(),
            team_a.clone(),
            0xfeed_face_cafe_0001,
            250,
            250,
        )
        .expect("core1 init");
        let mut snap1 = core1.select_teams(1, 2, 3).expect("select1");
        // Play at least 2 turns so opponent reveals moves/items.
        for _ in 0..3 {
            if snap1["phase"] == "FINISHED" {
                break;
            }
            let opt = snap1["options"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["disabled"] == false)
                .unwrap()["value"]
                .as_str()
                .unwrap()
                .to_string();
            snap1 = core1.submit_option(&opt).expect("turn1");
        }
        let log1 = core1.export_protocol_log();
        assert!(!log1.is_empty());

        // Match 2: same shell -> rematch belief must activate at Team Preview.
        let mut core2 = RefugeCore::new(
            "AlphaRed".into(),
            "テスト".into(),
            team_a.clone(),
            0xfeed_face_cafe_0002,
            250,
            250,
        )
        .expect("core2 init");
        assert!(core2.set_rematch_protocol_lines(&log1));
        let snap2 = core2.select_teams(1, 2, 3).expect("select2");
        assert_eq!(snap2["rematchActive"], true);

        // Match 3: different shell -> rematch belief must stay inactive.
        let mut team_b = team_a;
        team_b[0].species_id = "raikou".into();
        team_b[0].moves = vec!["thunderbolt".into(), "hiddenpower".into(), "rest".into(), "sleeptalk".into()];
        let mut core3 = RefugeCore::new(
            "AlphaRed".into(),
            "テスト".into(),
            team_b,
            0xfeed_face_cafe_0003,
            250,
            250,
        )
        .expect("core3 init");
        assert!(core3.set_rematch_protocol_lines(&log1));
        let snap3 = core3.select_teams(1, 2, 3).expect("select3");
        assert_eq!(snap3["rematchActive"], false);
    }
}
