//! Minimal static vocabulary & Japanese text normalization for Gym Leader's Castle (`PS.cgi`).
//!
//! Zero dependency on `nc2000-engine` or `nc2000-bot`.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde::Deserialize;
use serde_json::Value;

pub const EMBEDDED_I18N_JA_JSON: &str = include_str!("../../../data/i18n-ja.json");
pub const EMBEDDED_DEX_JSON: &str = include_str!("../../../data/gen2stadium2.json");

#[derive(Clone, Debug)]
pub struct SpeciesMeta {
    pub id: String,
    pub name: String,
    pub num: u16,
    pub base_hp: i32,
    pub is_ghost: bool,
}

#[derive(Clone, Debug)]
pub struct MoveMeta {
    pub id: String,
    pub name: String,
    pub num: u16,
    pub pp: u32,
    pub no_pp_boosts: bool,
    pub target: String,
}

#[derive(Clone, Debug)]
pub struct Vocab {
    species_by_jp: HashMap<String, String>,
    species_meta: HashMap<String, SpeciesMeta>,
    moves_by_jp: HashMap<String, String>,
    moves_meta: HashMap<String, MoveMeta>,
    items_by_jp: HashMap<String, String>,
    item_name_by_id: HashMap<String, String>,
    types_by_jp: HashMap<String, &'static str>,
    stats_by_jp: HashMap<String, &'static str>,
}

#[derive(Deserialize)]
struct RawI18nJa {
    species: HashMap<String, String>,
    moves: HashMap<String, String>,
    items: HashMap<String, String>,
    #[serde(default)]
    types: HashMap<String, String>,
}

/// Canonical ASCII lowercase alphanumeric identifier (matching Showdown `toID`).
pub fn toid(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Fold fullwidth ASCII (`！..～`, `U+FF01..=U+FF5E`) to ASCII and `U+3000` to `' '`.
pub fn fold_fullwidth_ascii(s: &str) -> String {
    s.chars()
        .map(|c| match c as u32 {
            0xFF01..=0xFF5E => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            0x3000 => ' ',
            _ => c,
        })
        .collect()
}

/// Normalize Japanese lookup key: fold fullwidth alphanumerics, unify dash/minus variants
/// to `ー` (`U+30FC`), strip whitespace & item bullets (`◯`/`○`/`●`), and strip `♂`/`♀`
/// unless `keep_gender` is true.
pub fn norm_key(s: &str, keep_gender: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let ch = match ch as u32 {
            0xFF10..=0xFF19 | 0xFF21..=0xFF3A | 0xFF41..=0xFF5A => {
                char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch)
            }
            _ => ch,
        };
        match ch {
            '\u{2212}' | '\u{FF0D}' | '\u{2015}' | '\u{2010}' | '\u{2013}' | '\u{2014}' | '-' => {
                out.push('ー')
            }
            '◯' | '○' | '●' | '\u{3000}' => {}
            '♂' | '♀' if !keep_gender => {}
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
    }
    out
}

/// Normalize trainer name for exact winner-banner comparison without collapsing `−` to `ー`.
pub fn norm_trainer_compare(s: &str) -> String {
    let decoded = s.replace("&nbsp;", " ");
    fold_fullwidth_ascii(&decoded)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Map canonical item id to `PDINPUT.cgi` numeric item code.
/// Never silently rewrites inert items (`bitterberry` stays `84`, `iceberry` stays `81`).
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
        "bitterberry" => 84,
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
        "mail" | "flowermail" => 159,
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
        "sportball" | "parkball" => 178,
        "surfmail" => 182,
        "litebluemail" => 183,
        "portraitmail" => 184,
        "lovelymail" => 185,
        "eonmail" => 186,
        "morphmail" => 187,
        "blueskymail" => 188,
        "musicmail" => 189,
        "miragemail" => 190,
        _ => return None,
    };
    Some(code)
}

impl Vocab {
    /// Construct a fresh `Vocab` explicitly from `i18n-ja.json` and `gen2stadium2.json`.
    pub fn from_json(i18n_json: &str, dex_json: &str) -> Result<Self, String> {
        let i18n: RawI18nJa =
            serde_json::from_str(i18n_json).map_err(|e| format!("parse i18n-ja JSON: {e}"))?;
        let dex: Value =
            serde_json::from_str(dex_json).map_err(|e| format!("parse dex JSON: {e}"))?;

        let mut species_by_jp = HashMap::new();
        for (id, jp) in &i18n.species {
            species_by_jp.insert(norm_key(jp, true), id.clone());
        }

        let mut species_meta = HashMap::new();
        if let Some(obj) = dex.get("species").and_then(Value::as_object) {
            for (id, entry) in obj {
                let name = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(id.as_str())
                    .to_string();
                let num = entry.get("num").and_then(Value::as_u64).unwrap_or(0) as u16;
                let base_hp = entry
                    .get("baseStats")
                    .and_then(|b| b.get("hp"))
                    .and_then(Value::as_i64)
                    .unwrap_or(0) as i32;
                let is_ghost = entry
                    .get("types")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("Ghost")));
                species_meta.insert(
                    id.clone(),
                    SpeciesMeta {
                        id: id.clone(),
                        name,
                        num,
                        base_hp,
                        is_ghost,
                    },
                );
            }
        }

        let mut moves_by_jp = HashMap::new();
        for (id, jp) in &i18n.moves {
            if id.starts_with("hiddenpower") && id != "hiddenpower" {
                continue;
            }
            moves_by_jp.insert(norm_key(jp, false), id.clone());
        }
        for (jp, id) in [
            ("めざめるパワー", "hiddenpower"),
            ("オウムがえし", "mirrormove"),
            ("オウム返し", "mirrormove"),
            ("はっぱカッター", "razorleaf"),
            ("10まんボルト", "thunderbolt"),
            ("テクスチャー2", "conversion2"),
            ("とびひざげり", "highjumpkick"),
            ("とびげり", "jumpkick"),
            ("だいばくはつ", "explosion"),
            ("じばく", "selfdestruct"),
            ("のしかかり", "bodyslam"),
            ("すてみタックル", "doubleedge"),
            ("ばくれつパンチ", "dynamicpunch"),
            ("くろいまなざし", "meanlook"),
            ("クモのす", "spiderweb"),
            ("こうそくスピン", "rapidspin"),
            ("しんぴのまもり", "safeguard"),
            ("しろいきり", "mist"),
            ("ひかりのかべ", "lightscreen"),
            ("リフレクター", "reflect"),
            ("やどりぎのタネ", "leechseed"),
            ("まきびし", "spikes"),
            ("いやしのすず", "healbell"),
            ("ほろびのうた", "perishsong"),
            ("みちづれ", "destinybond"),
            ("はらだいこ", "bellydrum"),
            ("いたみわけ", "painsplit"),
        ] {
            moves_by_jp.insert(norm_key(jp, false), id.to_string());
        }

        let mut moves_meta = HashMap::new();
        if let Some(obj) = dex.get("moves").and_then(Value::as_object) {
            for (id, entry) in obj {
                let name = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(id.as_str())
                    .to_string();
                let num = entry.get("num").and_then(Value::as_u64).unwrap_or(0) as u16;
                let pp = entry.get("pp").and_then(Value::as_u64).unwrap_or(5) as u32;
                let no_pp_boosts = entry
                    .get("noPPBoosts")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    || matches!(id.as_str(), "sketch" | "struggle");
                let target = entry
                    .get("target")
                    .and_then(Value::as_str)
                    .unwrap_or("normal")
                    .to_string();
                moves_meta.insert(
                    id.clone(),
                    MoveMeta {
                        id: id.clone(),
                        name,
                        num,
                        pp,
                        no_pp_boosts,
                        target,
                    },
                );
            }
        }

        let mut items_by_jp = HashMap::new();
        for (id, jp) in &i18n.items {
            items_by_jp.insert(norm_key(jp, false), id.clone());
        }
        for (jp, id) in [
            ("くろいめがね", "blackglasses"),
            ("きのみ", "berry"),
            ("おうごんのみ", "goldberry"),
            ("おうごんのきのみ", "goldberry"),
            ("きのみジュース", "berryjuice"),
            ("きせきのみ", "miracleberry"),
            ("きせきのきのみ", "miracleberry"),
            ("はっかのみ", "mintberry"),
            ("はっかのきのみ", "mintberry"),
            ("まひなおしのみ", "przcureberry"),
            ("まひなおしのきのみ", "przcureberry"),
            ("どくけしのみ", "psncureberry"),
            ("どくけしのきのみ", "psncureberry"),
            ("にがいきのみ", "bitterberry"),
            ("こおったきのみ", "iceberry"),
            ("こおりなおしのみ", "iceberry"),
            ("こおりなおしのきのみ", "iceberry"),
            ("やけたきのみ", "burntberry"),
            ("やけどなおしのみ", "burntberry"),
            ("やけどなおしのきのみ", "burntberry"),
            ("ふしぎなきのみ", "mysteryberry"),
            ("ふしぎのきのみ", "mysteryberry"),
            ("はかいのいでんし", "berserkgene"),
            ("たべのこし", "leftovers"),
            ("ひかりのこな", "brightpowder"),
            ("せんせいのツメ", "quickclaw"),
            ("きあいのハチマキ", "focusband"),
            ("みずたまリボン", "polkadotbow"),
            ("ピンクのリボン", "pinkbow"),
            ("はながらメール", "mail"),
            ("はながらボール", "mail"),
            ("パークボール", "sportball"),
            ("コンペボール", "sportball"),
            ("なみのりメール", "surfmail"),
            ("みずいろメール", "litebluemail"),
            ("にがおえメール", "portraitmail"),
            ("ラブリーメール", "lovelymail"),
            ("ブイメール", "eonmail"),
            ("へんしんメール", "morphmail"),
            ("あおぞらメール", "blueskymail"),
            ("おんぷメール", "musicmail"),
            ("まぼろしメール", "miragemail"),
        ] {
            items_by_jp.insert(norm_key(jp, false), id.to_string());
        }

        let mut item_name_by_id = HashMap::new();
        if let Some(obj) = dex.get("items").and_then(Value::as_object) {
            for (id, entry) in obj {
                if let Some(name) = entry.get("name").and_then(Value::as_str) {
                    item_name_by_id.insert(id.clone(), name.to_string());
                }
            }
        }

        let mut types_by_jp = HashMap::new();
        let canonical_type = |en_key: &str| -> Option<&'static str> {
            match en_key.to_ascii_lowercase().as_str() {
                "normal" => Some("Normal"),
                "fire" => Some("Fire"),
                "water" => Some("Water"),
                "electric" => Some("Electric"),
                "grass" => Some("Grass"),
                "ice" => Some("Ice"),
                "fighting" => Some("Fighting"),
                "poison" => Some("Poison"),
                "ground" => Some("Ground"),
                "flying" => Some("Flying"),
                "psychic" => Some("Psychic"),
                "bug" => Some("Bug"),
                "rock" => Some("Rock"),
                "ghost" => Some("Ghost"),
                "dragon" => Some("Dragon"),
                "dark" => Some("Dark"),
                "steel" => Some("Steel"),
                _ => None,
            }
        };
        for (en_id, jp) in &i18n.types {
            if let Some(en) = canonical_type(en_id) {
                types_by_jp.insert(norm_key(jp, false), en);
            }
        }
        for (jp, en) in [
            ("ノーマル", "Normal"),
            ("ほのお", "Fire"),
            ("炎", "Fire"),
            ("みず", "Water"),
            ("水", "Water"),
            ("でんき", "Electric"),
            ("電気", "Electric"),
            ("くさ", "Grass"),
            ("草", "Grass"),
            ("こおり", "Ice"),
            ("氷", "Ice"),
            ("かくとう", "Fighting"),
            ("格闘", "Fighting"),
            ("どく", "Poison"),
            ("毒", "Poison"),
            ("じめん", "Ground"),
            ("地面", "Ground"),
            ("ひこう", "Flying"),
            ("飛行", "Flying"),
            ("エスパー", "Psychic"),
            ("むし", "Bug"),
            ("虫", "Bug"),
            ("いわ", "Rock"),
            ("岩", "Rock"),
            ("ゴースト", "Ghost"),
            ("ドラゴン", "Dragon"),
            ("あく", "Dark"),
            ("悪", "Dark"),
            ("はがね", "Steel"),
            ("鋼", "Steel"),
        ] {
            types_by_jp.insert(norm_key(jp, false), en);
        }

        let mut stats_by_jp = HashMap::new();
        for (jp, stat) in [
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
            ("めいちゅうりつ", "accuracy"),
            ("命中", "accuracy"),
            ("命中率", "accuracy"),
            ("かいひ", "evasion"),
            ("かいひりつ", "evasion"),
            ("回避", "evasion"),
            ("回避率", "evasion"),
        ] {
            stats_by_jp.insert(norm_key(jp, false), stat);
        }

        Ok(Self {
            species_by_jp,
            species_meta,
            moves_by_jp,
            moves_meta,
            items_by_jp,
            item_name_by_id,
            types_by_jp,
            stats_by_jp,
        })
    }

    /// Build a fresh `Vocab` from the bundled Gen 2 Japanese i18n and Stadium 2 dex tables.
    pub fn embedded() -> Self {
        Self::from_json(EMBEDDED_I18N_JA_JSON, EMBEDDED_DEX_JSON)
            .expect("embedded i18n-ja.json & gen2stadium2.json must be valid")
    }

    /// Shared immutable reference to the embedded vocabulary (convenience helper for CLI/callers).
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<Vocab> = OnceLock::new();
        SHARED.get_or_init(Self::embedded)
    }

    /// Nidoran-safe species lookup: exact `norm_key(raw, true)` first, then strip at most one trailing `♂`/`♀`.
    pub fn lookup_species(&self, raw: &str) -> Option<&str> {
        let key = norm_key(raw, true);
        if let Some(id) = self.species_by_jp.get(&key) {
            return Some(id.as_str());
        }
        let trimmed = key.strip_suffix('♂').or_else(|| key.strip_suffix('♀'))?;
        self.species_by_jp.get(trimmed).map(String::as_str)
    }

    pub fn lookup_move(&self, raw: &str) -> Option<&str> {
        self.moves_by_jp
            .get(&norm_key(raw, false))
            .map(String::as_str)
    }

    pub fn lookup_item(&self, raw: &str) -> Option<&str> {
        self.items_by_jp
            .get(&norm_key(raw, false))
            .map(String::as_str)
    }

    pub fn lookup_type(&self, raw: &str) -> Option<&'static str> {
        let trimmed = raw.trim().trim_end_matches("タイプ");
        self.types_by_jp.get(&norm_key(trimmed, false)).copied()
    }

    pub fn lookup_stat(&self, raw: &str) -> Option<&'static str> {
        self.stats_by_jp.get(&norm_key(raw, false)).copied()
    }

    pub fn species_meta(&self, id: &str) -> Option<&SpeciesMeta> {
        self.species_meta.get(id)
    }

    pub fn move_meta(&self, id: &str) -> Option<&MoveMeta> {
        self.moves_meta.get(id)
    }

    pub fn species_display<'a>(&'a self, id: &'a str) -> &'a str {
        self.species_meta
            .get(id)
            .map(|m| m.name.as_str())
            .unwrap_or(id)
    }

    pub fn move_display<'a>(&'a self, id: &'a str) -> &'a str {
        self.moves_meta
            .get(id)
            .map(|m| m.name.as_str())
            .unwrap_or(id)
    }

    pub fn item_display<'a>(&'a self, id: &'a str) -> &'a str {
        self.item_name_by_id
            .get(id)
            .map(String::as_str)
            .unwrap_or(id)
    }

    pub fn move_targets_self(&self, mv_id: &str, actor_species_id: &str) -> bool {
        if mv_id == "curse" {
            let is_ghost = self
                .species_meta
                .get(actor_species_id)
                .is_some_and(|s| s.is_ghost);
            return !is_ghost;
        }
        let target = self
            .moves_meta
            .get(mv_id)
            .map(|m| m.target.as_str())
            .unwrap_or("normal");
        matches!(
            target,
            "self" | "all" | "allySide" | "allyTeam" | "adjacentAllyOrSelf"
        )
    }

    /// Gen 2 legal max-HP range `[lo, hi]` for `(species_id, level)` (matching Gate B oracle).
    pub fn legal_hp_bounds(&self, species_id: &str, level: u8) -> Option<(i32, i32)> {
        let base_hp = self.species_meta.get(species_id)?.base_hp;
        if base_hp <= 0 {
            return None;
        }
        let lv = level.max(1) as i32;
        let lo = ((2 * base_hp) * lv) / 100 + lv + 10;
        let hi = ((2 * base_hp + 30 + 64) * lv) / 100 + lv + 10;
        Some((lo, hi))
    }
}
