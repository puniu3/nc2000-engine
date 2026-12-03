//! Static-hosted Gym Leader's Castle Refuge WASM runtime.
//!
//! Runs the authoritative `nc2000-engine` (`Ruleset::castle_free()`) battle engine
//! and flagship `nc2000-bot` (`BlindAgent`, `CF-V_net` / `P_net` / `Belief` / `Observer`)
//! directly inside a browser Web Worker, rendering authentic `PS.cgi` Japanese turn logs
//! and snapshots for `refuge/app.js`.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

use nc2000_bot::belief::DEFAULT_REMATCH_SAME_PROB;
use nc2000_bot::preview::MetaPool;
use nc2000_bot::{Agent, BlindAgent, Observer, ProtocolTracker, RmConfig, SplitMix64};
use nc2000_engine::battle::{Outcome, PokemonSet, SearchChoice};
use nc2000_engine::dex::{toid, Dex, MoveId};
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::{Battle, Gender, RequestKind, Status};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use wasm_bindgen::prelude::*;

const DEX_JSON: &str = include_str!("../../../data/gen2stadium2.json");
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

#[derive(Deserialize)]
struct RawPoolTeam {
    id: String,
    #[serde(rename = "drawWeight", default = "default_weight")]
    draw_weight: f64,
    sets: Vec<PokemonSet>,
}

fn default_weight() -> f64 {
    1.0
}

struct SharedAssets {
    dex: Dex,
    i18n: RawI18nJa,
    meta_pool: Arc<MetaPool>,
    team_pool: Vec<RawPoolTeam>,
    prod_search_c: f64,
    prod_battle_adaptive_cap: u32,
    prod_preview_iters: u32,
}

fn assets() -> &'static SharedAssets {
    static ASSETS: OnceLock<SharedAssets> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let dex = Dex::from_json(DEX_JSON).expect("embedded gen2stadium2.json");
        let i18n: RawI18nJa = serde_json::from_str(I18N_JA_JSON).expect("embedded i18n-ja.json");
        let meta_pool: MetaPool =
            serde_json::from_str(BELIEF_POOL_JSON).expect("embedded belief-pool-v3.json");
        let raw_pool: RawTeamPool =
            serde_json::from_str(TEAM_POOL_JSON).expect("embedded team-pool-v5.json");
        let live_search: LiveSearchCfg =
            serde_json::from_str(LIVE_SEARCH_JSON).expect("embedded live-search.json");
        let profiles: SearchProfilesCfg =
            serde_json::from_str(SEARCH_PROFILES_JSON).expect("embedded search-profiles.json");
        let prod_battle_adaptive_cap = live_search.battle.get("adaptive").copied().unwrap_or(243_000);
        SharedAssets {
            dex,
            i18n,
            meta_pool: Arc::new(meta_pool),
            team_pool: raw_pool.teams,
            prod_search_c: profiles.blind.c,
            prod_battle_adaptive_cap,
            prod_preview_iters: live_search.unknown_preview,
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

fn parse_ko(ko: &str) -> [u8; 4] {
    let bytes = ko.trim().as_bytes();
    if bytes.len() == 4 {
        let mut out = [15u8; 4];
        for i in 0..4 {
            out[i] = match bytes[i] {
                b'0'..=b'9' => bytes[i] - b'0',
                b'a'..=b'f' => bytes[i] - b'a' + 10,
                b'A'..=b'F' => bytes[i] - b'A' + 10,
                _ => 15,
            };
        }
        return out;
    }
    [15, 15, 15, 15]
}

fn js_mon_to_pokemon_set(dex: &Dex, m: &JsMonSpec) -> Result<PokemonSet, String> {
    let sp_id = dex
        .species
        .id(&toid(&m.species_id))
        .ok_or_else(|| format!("unknown species: {}", m.species_id))?;
    let sp = dex.species.get(sp_id);

    let [atk_dv, def_dv, spe_dv, spc_dv] = parse_ko(&m.ko);
    let hp_dv = ((atk_dv & 1) << 3) | ((def_dv & 1) << 2) | ((spe_dv & 1) << 1) | (spc_dv & 1);
    let mut ivs = BTreeMap::new();
    ivs.insert("hp".to_string(), hp_dv * 2);
    ivs.insert("atk".to_string(), atk_dv * 2);
    ivs.insert("def".to_string(), def_dv * 2);
    ivs.insert("spa".to_string(), spc_dv * 2);
    ivs.insert("spd".to_string(), spc_dv * 2);
    ivs.insert("spe".to_string(), spe_dv * 2);

    let dos = if m.dos.len() == 5 {
        [m.dos[0], m.dos[1], m.dos[2], m.dos[3], m.dos[4]]
    } else {
        [63, 63, 63, 63, 63]
    };
    let mut evs = BTreeMap::new();
    evs.insert("hp".to_string(), (dos[0].min(63)) * 4 + 3);
    evs.insert("atk".to_string(), (dos[1].min(63)) * 4 + 3);
    evs.insert("def".to_string(), (dos[2].min(63)) * 4 + 3);
    evs.insert("spa".to_string(), (dos[4].min(63)) * 4 + 3);
    evs.insert("spd".to_string(), (dos[4].min(63)) * 4 + 3);
    evs.insert("spe".to_string(), (dos[3].min(63)) * 4 + 3);

    let mut moves = Vec::with_capacity(4);
    for raw in m.moves.iter().take(4) {
        let mid = toid(raw);
        if mid.is_empty() {
            continue;
        }
        let move_id = dex
            .moves
            .id(&mid)
            .ok_or_else(|| format!("unknown move: {raw}"))?;
        moves.push(dex.moves.get(move_id).name.clone());
    }
    if moves.is_empty() {
        return Err(format!("no moves on {}", m.species_id));
    }

    let item = if m.item_id.is_empty() {
        String::new()
    } else if let Some(iid) = dex.items.id(&toid(&m.item_id)) {
        dex.items.get(iid).name.clone()
    } else {
        m.item_id.clone()
    };

    let has_frustration = moves.iter().any(|mv| toid(mv) == "frustration");

    Ok(PokemonSet {
        name: sp.name.clone(),
        species: sp.name.clone(),
        item,
        ability: String::new(),
        moves,
        level: m.level,
        evs: Some(evs),
        ivs: Some(ivs),
        happiness: Some(if has_frustration { 0 } else { 255 }),
        gender: None,
    })
}

fn pokemon_set_to_js_roster(set: &PokemonSet) -> Value {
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
    json!({
        "speciesId": toid(&set.species),
        "level": set.level,
        "itemId": toid(&set.item),
        "ko": ko,
    })
}

fn jp_species(i18n: &RawI18nJa, dex: &Dex, raw_id_or_name: &str) -> String {
    let id = toid(raw_id_or_name);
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
    raw_id_or_name.to_string()
}

fn jp_move(i18n: &RawI18nJa, dex: &Dex, raw_id_or_name: &str) -> String {
    let mut id = toid(raw_id_or_name);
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
    if let Some(jp) = i18n.items.get(&id) {
        return jp.clone();
    }
    match id.as_str() {
        "mail" | "flowermail" => "はながらメール".to_string(),
        "sportball" | "parkball" => "パークボール".to_string(),
        "surfmail" => "なみのりメール".to_string(),
        "litebluemail" => "みずいろメール".to_string(),
        "portraitmail" => "にがおえメール".to_string(),
        "lovelymail" => "ラブリーメール".to_string(),
        "eonmail" => "ブイメール".to_string(),
        "morphmail" => "へんしんメール".to_string(),
        "blueskymail" => "あおぞらメール".to_string(),
        "musicmail" => "おんぷメール".to_string(),
        "miragemail" => "まぼろしメール".to_string(),
        _ => {
            if let Some(iid) = dex.items.id(&id) {
                dex.items.get(iid).name.clone()
            } else {
                raw_id_or_name.to_string()
            }
        }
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

fn draw_bot_team(pool: &[RawPoolTeam], rng: &mut SplitMix64) -> (String, Vec<PokemonSet>) {
    let total: f64 = pool.iter().map(|t| t.draw_weight.max(0.0)).sum();
    let mut r = rng.next_f64() * total;
    for t in pool {
        let w = t.draw_weight.max(0.0);
        if r <= w {
            return (t.id.clone(), t.sets.clone());
        }
        r -= w;
    }
    let last = pool.last().expect("non-empty team-pool-v5");
    (last.id.clone(), last.sets.clone())
}

struct CastleLogRenderer {
    bot_name: String,
    player_name: String,
    log_cursor: usize,
    active_hp: [i32; 2],
    active_sp: [String; 2],
    last_actor_side: usize,
}

impl CastleLogRenderer {
    fn new(bot_name: String, player_name: String) -> Self {
        Self {
            bot_name,
            player_name,
            log_cursor: 0,
            active_hp: [0, 0],
            active_sp: [String::new(), String::new()],
            last_actor_side: 0,
        }
    }

    fn p_line(&self, side: usize, inner: &str) -> String {
        let align = if side == 0 { "left" } else { "right" };
        format!("<P ALIGN=\"{align}\">{inner}</P>")
    }

    fn trainer_name(&self, side: usize) -> &str {
        if side == 0 {
            &self.bot_name
        } else {
            &self.player_name
        }
    }

    fn consume_new_lines(&mut self, log: &[String], dex: &Dex, i18n: &RawI18nJa) -> String {
        let mut out: Vec<String> = Vec::new();
        let mut i = self.log_cursor;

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
        match tag {
            "switch" | "drag" => {
                if parts.len() >= 5 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let raw_sp = parts[3].split(',').next().unwrap_or(raw_name);
                        let sp = jp_species(i18n, dex, raw_sp);
                        if let Some((cur, _)) = parse_hp_token(parts[4]) {
                            self.active_hp[side] = cur;
                        }
                        self.active_sp[side] = sp.clone();
                        let tr = escape_html(self.trainer_name(side));
                        if tag == "drag" {
                            out.push(self.p_line(
                                side,
                                &format!("<B>{}</B>がひきずりだされた！", escape_html(&sp)),
                            ));
                        } else {
                            out.push(format!(
                                "{}<BR><BR>",
                                self.p_line(
                                    side,
                                    &format!("<B>{tr}</B>は<B>{}</B>を繰り出した！", escape_html(&sp))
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
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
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
            "-damage" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let prev = self.active_hp[side];
                        let cur = parse_hp_token(parts[3]).map(|(c, _)| c).unwrap_or(0);
                        self.active_hp[side] = cur;
                        let from = extract_from_tag(&parts[4..]);
                        let align_side = if from.is_some() { side } else { self.last_actor_side };
                        let flavor = match from {
                            Some(f) if f.eq_ignore_ascii_case("recoil") => {
                                Some(format!("<B>{}</B>は攻撃の反動をうけた！<BR>", escape_html(&sp)))
                            }
                            Some("psn") | Some("tox") => {
                                Some(format!("<B>{}</B>はどくのダメージをうけた！<BR>", escape_html(&sp)))
                            }
                            Some("brn") => {
                                Some(format!("<B>{}</B>はやけどのダメージをうけた！<BR>", escape_html(&sp)))
                            }
                            Some(f) if f.eq_ignore_ascii_case("leech seed") => {
                                Some(format!("<B>{}</B>はやどりぎで体力を奪われた！<BR>", escape_html(&sp)))
                            }
                            Some(f) if f.eq_ignore_ascii_case("spikes") => {
                                Some(format!("<B>{}</B>はまきびしのダメージを受けた！<BR>", escape_html(&sp)))
                            }
                            Some(f) if f.eq_ignore_ascii_case("sandstorm") => {
                                Some(format!("すなあらしが<B>{}</B>を襲う！<BR>", escape_html(&sp)))
                            }
                            Some(f) if f.eq_ignore_ascii_case("curse") => {
                                Some(format!("<B>{}</B>はのろわれている！<BR>", escape_html(&sp)))
                            }
                            Some(f) if f.eq_ignore_ascii_case("confusion") => {
                                Some(format!("<B>{}</B>はわけもわからず自分を攻撃した！<BR>", escape_html(&sp)))
                            }
                            Some(f) if f.eq_ignore_ascii_case("nightmare") => {
                                Some(format!("<B>{}</B>はあくむにうなされている！<BR>", escape_html(&sp)))
                            }
                            _ => None,
                        };
                        let hp_line = format!("<B>{}</B>の HP {prev}→ {cur}", escape_html(&sp));
                        let inner = match flavor {
                            Some(fl) => format!("{fl}{hp_line}"),
                            None => hp_line,
                        };
                        out.push(self.p_line(align_side, &inner));
                    }
                }
            }
            "-heal" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let prev = self.active_hp[side];
                        let cur = parse_hp_token(parts[3]).map(|(c, _)| c).unwrap_or(prev);
                        self.active_hp[side] = cur;
                        let from = extract_from_tag(&parts[4..]);
                        let prefix = match from {
                            Some(f) if f.to_ascii_lowercase().contains("leftovers") => {
                                format!("<B>{}</B>はたべのこしでＨＰを回復<BR>", escape_html(&sp))
                            }
                            Some(f) if f.starts_with("item: ") => {
                                let it = jp_item(i18n, dex, f.trim_start_matches("item: "));
                                format!("<B>{}</B>は<B>{}</B>でＨＰを回復した！<BR>", escape_html(&sp), escape_html(&it))
                            }
                            _ => format!("<B>{}</B>はＨＰを回復した。<BR>", escape_html(&sp)),
                        };
                        out.push(self.p_line(
                            side,
                            &format!("{prefix}<B>{}</B>の HP {prev}→ {cur}", escape_html(&sp)),
                        ));
                    }
                }
            }
            "-sethp" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let prev = self.active_hp[side];
                        let cur = parse_hp_token(parts[3]).map(|(c, _)| c).unwrap_or(prev);
                        self.active_hp[side] = cur;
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
                out.push(self.p_line(self.last_actor_side, "効果はいまひとつのようだ"));
            }
            "-immune" => {
                if parts.len() >= 3 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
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
                out.push(self.p_line(self.last_actor_side, "しかしうまく決まらなかった！"));
            }
            "-status" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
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
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let msg = match parts[3] {
                            "slp" => "は目を覚ました！",
                            "frz" => "のこおりがとけた！",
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
                if parts.len() >= 5 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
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
            "-enditem" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let it = jp_item(i18n, dex, parts[3]);
                        out.push(self.p_line(
                            side,
                            &format!("<B>{}</B>は<B>{}</B>を使った！", escape_html(&sp), escape_html(&it)),
                        ));
                    }
                }
            }
            "cant" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let msg = match parts[3] {
                            "slp" => "はぐうぐう眠っている！",
                            "par" => "はしびれて動けない！",
                            "frz" => "は凍って動けない！",
                            "flinch" => "はひるんで技が出せない！",
                            "recharge" => "は反動で動けない！",
                            "Disable" => "の技はふうじられている！",
                            _ => "は動けない！",
                        };
                        out.push(self.p_line(side, &format!("<B>{}</B>{msg}", escape_html(&sp))));
                    }
                }
            }
            "-start" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let eff = parts[3].trim_start_matches("move: ");
                        let msg = match eff {
                            "confusion" => Some("は混乱した！"),
                            "Substitute" => Some("は身代わりを出した！"),
                            "Leech Seed" => Some("にたねをうえつけた！"),
                            "Disable" => Some("の技をふうじた！"),
                            "Encore" => Some("はアンコールを受けた！"),
                            "perish3" => Some("はほろびのカウントがはじまった！（あと3）"),
                            "perish2" => Some("はほろびのカウントが2になった！"),
                            "perish1" => Some("はほろびのカウントが1になった！"),
                            "perish0" => Some("はほろびのカウントが0になった！"),
                            "Curse" => Some("はのろいをかけられた！"),
                            "Focus Energy" => Some("ははりきっている！"),
                            "Attract" => Some("はメロメロになった！"),
                            _ => None,
                        };
                        if let Some(m) = msg {
                            out.push(self.p_line(side, &format!("<B>{}</B>{m}", escape_html(&sp))));
                        }
                    }
                }
            }
            "-end" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let eff = parts[3].trim_start_matches("move: ");
                        let msg = match eff {
                            "confusion" => Some("の混乱がとけた！"),
                            "Substitute" => Some("の身代わりは消えた…"),
                            "Disable" => Some("のかなしばりがとけた！"),
                            "Encore" => Some("のアンコール状態がとけた！"),
                            _ => None,
                        };
                        if let Some(m) = msg {
                            out.push(self.p_line(side, &format!("<B>{}</B>{m}", escape_html(&sp))));
                        }
                    }
                }
            }
            "-activate" => {
                if parts.len() >= 4 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        let eff = parts[3];
                        let msg = match eff {
                            "move: Protect" => Some("は攻撃から身を守った！"),
                            "item: Quick Claw" => Some("はせんせいのツメで先制した！"),
                            "item: Focus Band" => Some("はきあいのハチマキで持ちこたえた！"),
                            "confusion" => Some("は混乱している！"),
                            "Substitute" => Some("の身代わりがダメージをうけた！"),
                            "move: Destiny Bond" => Some("は相手を道連れにした！"),
                            "trapped" => Some("は逃げられなくなった！"),
                            _ => None,
                        };
                        if let Some(m) = msg {
                            out.push(self.p_line(side, &format!("<B>{}</B>{m}", escape_html(&sp))));
                        }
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
                    let verb = if tag == "-sidestart" { "の効果が現れた！" } else { "の効果が切れた。" };
                    out.push(self.p_line(side, &format!("<B>{jp}</B>{verb}")));
                }
            }
            "-weather" => {
                if parts.len() >= 3 {
                    let msg = match parts[2] {
                        "SunnyDay" => Some("日差しが強くなった！"),
                        "RainDance" => Some("雨が降り始めた！"),
                        "Sandstorm" => Some("砂嵐が吹き始めた！"),
                        "none" => Some("天気が元に戻った。"),
                        _ => None,
                    };
                    if let Some(m) = msg {
                        out.push(self.p_line(self.last_actor_side, m));
                    }
                }
            }
            "faint" => {
                if parts.len() >= 3 {
                    if let Some((side, raw_name)) = parse_ident(parts[2]) {
                        let sp = if self.active_sp[side].is_empty() {
                            jp_species(i18n, dex, raw_name)
                        } else {
                            self.active_sp[side].clone()
                        };
                        self.active_hp[side] = 0;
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

/// Core match controller (shared by WASM export and native Rust unit tests).
pub struct RefugeCore {
    bot_name: String,
    player_name: String,
    bot_team_id: String,
    bot_sets: Vec<PokemonSet>,
    player_sets: Vec<PokemonSet>,
    battle: Battle,
    bot_agent: BlindAgent,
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
        let a = assets();
        let mut rng = SplitMix64::new(seed ^ 0x9e3779b97f4a7c15);
        let (bot_team_id, bot_sets) = draw_bot_team(&a.team_pool, &mut rng);

        let mut player_sets = Vec::with_capacity(player_mons.len());
        for m in &player_mons {
            player_sets.push(js_mon_to_pokemon_set(&a.dex, m)?);
        }

        let seed_str = rng.battle_seed();

        let battle = Battle::from_fixture_with_ruleset(
            &a.dex,
            &seed_str,
            &bot_sets,
            &player_sets,
            Ruleset::castle_free(),
        )
        .map_err(|e| format!("battle init failed: {e:?}"))?;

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
        let rm_cfg = RmConfig {
            c: a.prod_search_c,
            iterations: effective_battle_iters,
            ..RmConfig::default()
        };
        let mut bot_agent = BlindAgent::new(rm_cfg, Arc::clone(&a.meta_pool), rng.next())
            .with_preview_iterations(effective_preview_iters);
        if use_adaptive {
            bot_agent = bot_agent.with_adaptive_battle_budget();
        }

        let renderer = CastleLogRenderer::new(bot_name.clone(), player_name.clone());

        Ok(Self {
            bot_name,
            player_name,
            bot_team_id,
            bot_sets,
            player_sets,
            battle,
            bot_agent,
            renderer,
            turn_logs: Vec::new(),
            last_turn_html: String::new(),
            option_map: HashMap::new(),
        })
    }

    pub fn bot_roster_json(&self) -> Value {
        Value::Array(self.bot_sets.iter().map(pokemon_set_to_js_roster).collect())
    }

    pub fn set_rematch_observer(&mut self, prev_obs: Arc<Observer>) {
        self.bot_agent
            .set_rematch_observer(prev_obs, DEFAULT_REMATCH_SAME_PROB);
    }

    pub fn set_rematch_protocol_lines(&mut self, lines: &[String]) -> bool {
        let a = assets();
        let Some(obs) =
            ProtocolTracker::observe_protocol_lines(&a.dex, 0, Ruleset::castle_free(), lines)
        else {
            return false;
        };
        if !obs.has_set_evidence() {
            return false;
        }
        self.set_rematch_observer(Arc::new(obs));
        true
    }

    pub fn export_protocol_log(&self) -> Vec<String> {
        export_p1_protocol_lines(&self.battle.log)
    }

    pub fn rematch_active(&self) -> bool {
        self.bot_agent
            .belief()
            .is_some_and(|b| b.rematch_active())
    }

    pub fn select_teams(&mut self, p1_1based: u8, p2_1based: u8, p3_1based: u8) -> Result<Value, String> {
        let a = assets();
        let bot_choices = self.battle.legal_choices(&a.dex, 0);
        if bot_choices.is_empty() {
            return Err("bot has no legal team preview choices".into());
        }
        let bot_pick = self.bot_agent.choose(&self.battle, &a.dex, 0, &bot_choices);
        let player_pick = SearchChoice::Team([p1_1based, p2_1based, p3_1based]);

        self.battle
            .apply_choices(&a.dex, [Some(bot_pick), Some(player_pick)])
            .map_err(|e| format!("team preview failed: {e:?}"))?;

        let html = self.renderer.consume_new_lines(&self.battle.log, &a.dex, &a.i18n);
        self.last_turn_html = html.clone();
        self.turn_logs.push(html);

        Ok(self.snapshot_json())
    }

    pub fn submit_option(&mut self, option_value: &str) -> Result<Value, String> {
        let a = assets();
        // Refresh legal choice map if needed.
        if self.option_map.is_empty() {
            let _ = self.build_player_options();
        }
        let player_choice = *self
            .option_map
            .get(option_value)
            .ok_or_else(|| format!("illegal option `{option_value}`"))?;

        let bot_choices = self.battle.legal_choices(&a.dex, 0);
        let bot_pick = if bot_choices.is_empty() {
            None
        } else {
            Some(self.bot_agent.choose(&self.battle, &a.dex, 0, &bot_choices))
        };

        self.battle
            .apply_choices(&a.dex, [bot_pick, Some(player_choice)])
            .map_err(|e| format!("apply_choices failed: {e:?}"))?;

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
            let b_pick = self.bot_agent.choose(&self.battle, &a.dex, 0, &b_choices);
            self.battle
                .apply_choices(&a.dex, [Some(b_pick), None])
                .map_err(|e| format!("bot forced switch failed: {e:?}"))?;
            guard += 1;
        }

        let html = self.renderer.consume_new_lines(&self.battle.log, &a.dex, &a.i18n);
        self.last_turn_html = html.clone();
        if !html.is_empty() {
            self.turn_logs.push(html);
        }

        Ok(self.snapshot_json())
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
                        let mon = &self.battle.sides[1].roster[slot as usize];
                        let sp = jp_species(&a.i18n, &a.dex, a.dex.species.key(mon.species));
                        let st = if mon.status != Status::None && !mon.fainted {
                            "●"
                        } else {
                            "　"
                        };
                        let val = format!("C{pos}");
                        let label = format!("{}[{}/{}]{st}", pad_castle(&sp, 12), mon.hp, mon.maxhp);
                        self.option_map.insert(val.clone(), ch);
                        opts.push(json!({ "value": val, "label": label, "disabled": false }));
                    }
                }
            }
            return opts;
        }

        // RequestKind::Move: show active moves in slot order (W1..W4), Struggle/Lock as A if not in slots, then switches (C2..C3).
        let active_slot = self.battle.sides[1].active.unwrap_or(0) as usize;
        let active_mon = &self.battle.sides[1].roster[active_slot];
        let mut legal_moves: HashMap<MoveId, SearchChoice> = HashMap::new();
        for &ch in &legal {
            if let SearchChoice::Move(mid) = ch {
                legal_moves.insert(mid, ch);
            }
        }

        let mut matched_any_slot = false;
        for (i, slot) in active_mon.move_slots.iter().enumerate() {
            let mv_key = a.dex.moves.key(slot.id);
            let mv_jp = jp_move(&a.i18n, &a.dex, mv_key);
            let val = format!("W{}", i + 1);
            let label = format!("{} [{}]", pad_castle(&mv_jp, 16), slot.pp);
            if let Some(&ch) = legal_moves.get(&slot.id) {
                matched_any_slot = true;
                self.option_map.insert(val.clone(), ch);
                opts.push(json!({ "value": val, "label": label, "disabled": false }));
            } else {
                opts.push(json!({ "value": val, "label": label, "disabled": true }));
            }
        }

        // Locked / recharge / Struggle fallback (`Value="A"` like Castle).
        if !matched_any_slot {
            if let Some((&mid, &ch)) = legal_moves.iter().next() {
                let mv_jp = jp_move(&a.i18n, &a.dex, a.dex.moves.key(mid));
                self.option_map.insert("A".to_string(), ch);
                opts.insert(
                    0,
                    json!({ "value": "A", "label": format!("{} (自動)", mv_jp), "disabled": false }),
                );
            }
        }

        for &ch in &legal {
            if let SearchChoice::Switch(pos) = ch {
                let idx = (pos as usize).saturating_sub(1);
                if let Some(&slot) = self.battle.sides[1].party.get(idx) {
                    let mon = &self.battle.sides[1].roster[slot as usize];
                    let sp = jp_species(&a.i18n, &a.dex, a.dex.species.key(mon.species));
                    let st = if mon.status != Status::None && !mon.fainted {
                        "●"
                    } else {
                        ""
                    };
                    let val = format!("C{pos}");
                    let label = format!("{}[{}/{}]{st}", pad_castle(&sp, 10), mon.hp, mon.maxhp);
                    self.option_map.insert(val.clone(), ch);
                    opts.push(json!({ "value": val, "label": label, "disabled": false }));
                }
            }
        }

        opts
    }

    pub fn snapshot_json(&mut self) -> Value {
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
                _ => ("INPUT", None),
            }
        };

        let options = if phase == "INPUT" || phase == "CHANGE" {
            self.build_player_options()
        } else {
            Vec::new()
        };

        let active_view = |side: usize| -> Value {
            let Some(slot) = self.battle.sides[side].active else {
                return Value::Null;
            };
            let mon = &self.battle.sides[side].roster[slot as usize];
            json!({
                "jp": jp_species(&a.i18n, &a.dex, a.dex.species.key(mon.species)),
                "gender": gender_jp(mon.gender),
                "level": mon.level,
                "hp": mon.hp,
                "maxHp": mon.maxhp,
                "status": if mon.fainted { "fnt" } else { mon.status.as_str() },
            })
        };

        let player_team: Vec<Value> = self.battle.sides[1]
            .party
            .iter()
            .map(|&slot| {
                let mon = &self.battle.sides[1].roster[slot as usize];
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
                let item_jp = mon
                    .item
                    .map(|iid| jp_item(&a.i18n, &a.dex, a.dex.items.key(iid)))
                    .unwrap_or_default();
                json!({
                    "jp": jp_species(&a.i18n, &a.dex, a.dex.species.key(mon.species)),
                    "gender": gender_jp(mon.gender),
                    "level": mon.level,
                    "hp": mon.hp,
                    "maxHp": mon.maxhp,
                    "status": if mon.fainted { "fnt" } else { mon.status.as_str() },
                    "itemJp": item_jp,
                    "moves": moves,
                })
            })
            .collect();

        let bot_remaining = self.battle.sides[0]
            .party
            .iter()
            .filter(|&&slot| {
                let m = &self.battle.sides[0].roster[slot as usize];
                !m.fainted && m.hp > 0
            })
            .count();

        json!({
            "engine": "wasm-castle-free",
            "policyEpoch": nc2000_bot::compiled_preview::POLICY_EPOCH,
            "botTeamId": self.bot_team_id,
            "rematchActive": self.rematch_active(),
            "botName": self.bot_name,
            "playerName": self.player_name,
            "turn": self.battle.turn,
            "phase": phase,
            "winner": winner,
            "botActive": active_view(0),
            "playerActive": active_view(1),
            "botRemaining": bot_remaining,
            "playerTeam": player_team,
            "botRoster": self.bot_roster_json(),
            "playerRoster": self.player_sets.iter().map(pokemon_set_to_js_roster).collect::<Vec<_>>(),
            "options": options,
            "lastTurnHtml": self.last_turn_html,
            "turnLogs": self.turn_logs,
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
        })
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
    ) -> Result<RefugeSession, JsValue> {
        let player_mons: Vec<JsMonSpec> = serde_json::from_str(&player_mons_json)
            .map_err(|e| JsValue::from_str(&format!("invalid player_mons_json: {e}")))?;
        let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);
        let core = RefugeCore::new(
            bot_name,
            player_name,
            player_mons,
            seed,
            battle_iters,
            preview_iters,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        Ok(RefugeSession { core })
    }

    pub fn snapshot(&mut self) -> String {
        self.core.snapshot_json().to_string()
    }

    pub fn select_teams(&mut self, p1: u8, p2: u8, p3: u8) -> Result<String, JsValue> {
        self.core
            .select_teams(p1, p2, p3)
            .map(|v| v.to_string())
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn submit_option(&mut self, option_value: String) -> Result<String, JsValue> {
        self.core
            .submit_option(&option_value)
            .map(|v| v.to_string())
            .map_err(|e| JsValue::from_str(&e))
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
}

#[wasm_bindgen]
pub fn warmup_assets() -> String {
    let a = assets();
    json!({
        "ok": true,
        "policyEpoch": nc2000_bot::compiled_preview::POLICY_EPOCH,
        "castlePolicyEpoch": nc2000_bot::compiled_preview::CASTLE_POLICY_EPOCH,
        "teamPoolCount": a.team_pool.len(),
        "battleAdaptiveCap": a.prod_battle_adaptive_cap,
        "previewIters": a.prod_preview_iters,
        "searchC": a.prod_search_c,
    })
    .to_string()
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
