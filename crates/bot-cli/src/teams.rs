//! Showdown `.txt` team importer, PS packed-team codec (`pack`/`unpack`),
//! mandatory native canonicalization, and pool/team-dir selection.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use nc2000_bot::SplitMix64;
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex};
use nc2000_engine::rules::Ruleset;
use nc2000_engine::validate::{
    canonicalize_team_with_ruleset, validate_team_with_ruleset, Learnsets,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::assets::EMBEDDED_TEAM_POOL_V5_JSON;

const STAT_KEYS: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PoolEntry {
    pub id: String,
    #[serde(rename = "drawWeight", default = "default_weight")]
    pub draw_weight: f64,
    pub sets: Vec<PokemonSet>,
}

fn default_weight() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TeamPool {
    pub teams: Vec<PoolEntry>,
}

/// A selected team whose sets have passed `canonicalize_sets` for the target ruleset.
#[derive(Clone, Debug)]
pub struct ChosenTeam {
    pub id: String,
    pub label: String,
    pub sets: Vec<PokemonSet>,
}

/// Load the embedded v5 catalog pool (10-shell equal-weight anti-cycling strong generalist pool).
pub fn embedded_v5_pool() -> TeamPool {
    serde_json::from_str(EMBEDDED_TEAM_POOL_V5_JSON).expect("embedded v5 team-pool.json")
}

/// Load a team pool JSON file (`{ teams: [...] }`).
pub fn load_pool_file(path: &Path) -> Result<TeamPool, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let pool: TeamPool =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if pool.teams.is_empty() {
        return Err(format!("team pool {} has no teams", path.display()));
    }
    Ok(pool)
}

/// Scan a directory of Showdown `.txt` team files (e.g. `teams-nc2000/`) and build a uniform pool.
pub fn load_team_dir(
    dir: &Path,
    dex: &Dex,
    learnsets: &Learnsets,
    ruleset: Ruleset,
    validate: bool,
) -> Result<TeamPool, String> {
    let mut files: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("txt"))
                    .unwrap_or(false)
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("no .txt team files found in {}", dir.display()));
    }

    let mut teams = Vec::new();
    let mut failures = Vec::new();
    for file in files {
        let stem = file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("team")
            .to_string();
        let text = match fs::read_to_string(&file) {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("{stem}: read error {e}"));
                continue;
            }
        };
        let parsed = match import_showdown_txt(&text, dex) {
            Ok(s) if !s.is_empty() => s,
            Ok(_) => {
                failures.push(format!("{stem}: empty team"));
                continue;
            }
            Err(e) => {
                failures.push(format!("{stem}: {e}"));
                continue;
            }
        };
        let sets = match canonicalize_sets(&parsed, dex, learnsets, ruleset) {
            Ok(s) => s,
            Err(e) => {
                failures.push(format!("{stem}: canonicalize: {e}"));
                continue;
            }
        };
        if validate {
            let team_json = serde_json::to_string(&sets).unwrap_or_default();
            let v = validate_team_with_ruleset(dex, learnsets, &team_json, ruleset);
            if !v.get("ok").and_then(Value::as_bool).unwrap_or(false) {
                let errs = v
                    .get("errors")
                    .map(|x| x.to_string())
                    .unwrap_or_else(|| "invalid".to_string());
                failures.push(format!("{stem}: validation failed {errs}"));
                continue;
            }
        }
        teams.push(PoolEntry {
            id: stem,
            draw_weight: 1.0,
            sets,
        });
    }

    if teams.is_empty() {
        let preview = failures.into_iter().take(5).collect::<Vec<_>>().join(" | ");
        return Err(format!(
            "all teams failed while building --team-dir {}: {preview}",
            dir.display()
        ));
    }
    Ok(TeamPool { teams })
}

/// Select a team from `--team SPEC` against a loaded pool and canonicalize it for `ruleset`.
pub fn pick_team(
    spec: &str,
    pool: &TeamPool,
    pool_label: &str,
    dex: &Dex,
    learnsets: &Learnsets,
    ruleset: Ruleset,
    rng: &mut SplitMix64,
) -> Result<ChosenTeam, String> {
    let trimmed = spec.trim();
    if matches!(trimmed, "pool:flagship" | "pool:nash" | "flagship" | "nash") {
        return Err(format!(
            "retired team spec `{trimmed}`: use pool:random, pool:ID, pool:IDX, or FILE.json"
        ));
    }
    if let Some(which) = trimmed.strip_prefix("pool:") {
        let teams = &pool.teams;
        if teams.is_empty() {
            return Err(format!("pool `{pool_label}` has no teams"));
        }
        let idx = if which == "random" {
            let total: f64 = teams
                .iter()
                .map(|t| if t.draw_weight > 0.0 { t.draw_weight } else { 0.0 })
                .sum();
            if total > 0.0 {
                let mut r = rng.next_f64() * total;
                let mut chosen = teams.len() - 1;
                for (i, t) in teams.iter().enumerate() {
                    let w = if t.draw_weight > 0.0 { t.draw_weight } else { 0.0 };
                    if r < w {
                        chosen = i;
                        break;
                    }
                    r -= w;
                }
                chosen
            } else {
                rng.below(teams.len())
            }
        } else if let Some(pos) = teams.iter().position(|t| t.id == which) {
            pos
        } else if let Ok(n) = which.parse::<usize>() {
            if n < teams.len() {
                n
            } else {
                return Err(format!("pool index {n} out of range (len={})", teams.len()));
            }
        } else {
            return Err(format!("unknown pool team `{which}` in {pool_label}"));
        };
        let entry = &teams[idx];
        let sets = canonicalize_sets(&entry.sets, dex, learnsets, ruleset)?;
        return Ok(ChosenTeam {
            id: entry.id.clone(),
            label: format!("{pool_label}:pool:{}", entry.id),
            sets,
        });
    }

    // File path: either JSON (`[...]` or `{ sets: [...] }`) or Showdown `.txt`.
    let path = Path::new(trimmed);
    let raw = fs::read_to_string(path).map_err(|e| format!("read team `{trimmed}`: {e}"))?;
    let trimmed_bom = raw.trim_start_matches('\u{feff}').trim_start();
    let parsed: Vec<PokemonSet> = if trimmed_bom.starts_with('{') || trimmed_bom.starts_with('[') {
        let val: Value =
            serde_json::from_str(trimmed_bom).map_err(|e| format!("parse JSON team `{trimmed}`: {e}"))?;
        let arr = if val.is_array() {
            val
        } else if let Some(s) = val.get("sets") {
            s.clone()
        } else {
            return Err(format!("`{trimmed}`: expected JSON array or {{sets:[...]}}"));
        };
        serde_json::from_value(arr).map_err(|e| format!("decode sets `{trimmed}`: {e}"))?
    } else {
        import_showdown_txt(&raw, dex)?
    };
    let sets = canonicalize_sets(&parsed, dex, learnsets, ruleset)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("custom")
        .to_string();
    Ok(ChosenTeam {
        id: stem.clone(),
        label: stem,
        sets,
    })
}

/// Canonicalize `PokemonSet`s via the native engine validator.
/// Ensures EVs, IVs, Hidden Power DVs, gender, happiness, and Castle rules are resolved
/// identically for both external transport (PD0 cookie / PS `/utm`) and `ProtocolAgent`.
pub fn canonicalize_sets(
    sets: &[PokemonSet],
    dex: &Dex,
    learnsets: &Learnsets,
    ruleset: Ruleset,
) -> Result<Vec<PokemonSet>, String> {
    // Normalize partial Gen 2 EV/IV spreads before invoking engine canonicalizer so a
    // lone `spd` IV/EV is paired with `spa` instead of being clobbered by `spa` defaults.
    let mut pre = sets.to_vec();
    for s in &mut pre {
        pair_gen2_special_u16(&mut s.evs);
        pair_gen2_special_u8(&mut s.ivs);
    }
    let json = serde_json::to_string(&pre).map_err(|e| format!("serialize sets: {e}"))?;
    let res = canonicalize_team_with_ruleset(dex, learnsets, &json, ruleset);
    let ok = res.get("ok").and_then(Value::as_bool).unwrap_or(false);
    if ok {
        if let Some(team_val) = res.get("team").filter(|v| !v.is_null()) {
            let mut canon: Vec<PokemonSet> =
                serde_json::from_value(team_val.clone()).map_err(|e| format!("decode canon: {e}"))?;
            for s in &mut canon {
                if s.name.is_empty() {
                    s.name = s.species.clone();
                }
            }
            return Ok(canon);
        }
    }
    let errs = res
        .get("findings")
        .or_else(|| res.get("errors"))
        .map(|v| v.to_string())
        .unwrap_or_else(|| "unknown canonicalize failure".to_string());
    Err(format!("canonicalize_sets failed (ok={ok}): {errs}"))
}

fn pair_gen2_special_u16(map: &mut Option<BTreeMap<String, u16>>) {
    if let Some(m) = map.as_mut() {
        match (m.get("spa").copied(), m.get("spd").copied()) {
            (Some(v), None) => {
                m.insert("spd".to_string(), v);
            }
            (None, Some(v)) => {
                m.insert("spa".to_string(), v);
            }
            _ => {}
        }
    }
}

fn pair_gen2_special_u8(map: &mut Option<BTreeMap<String, u8>>) {
    if let Some(m) = map.as_mut() {
        match (m.get("spa").copied(), m.get("spd").copied()) {
            (Some(v), None) => {
                m.insert("spd".to_string(), v);
            }
            (None, Some(v)) => {
                m.insert("spa".to_string(), v);
            }
            _ => {}
        }
    }
}

fn resolve_species_name(raw: &str, dex: &Dex) -> String {
    let trimmed = raw.trim();
    let id = toid(trimmed);
    if let Some(sid) = dex.species.id(&id) {
        return dex.species.get(sid).name.clone();
    }
    trimmed.to_string()
}

fn resolve_move_name(raw: &str, dex: &Dex) -> String {
    let trimmed = raw.trim();
    let mut cleaned = trimmed.to_string();
    if let Some(open) = cleaned.find('[') {
        if let Some(close) = cleaned[open..].find(']') {
            let hp_type = cleaned[open + 1..open + close].trim();
            let prefix = cleaned[..open].trim();
            if toid(prefix) == "hiddenpower" && !hp_type.is_empty() {
                cleaned = format!("Hidden Power {hp_type}");
            }
        }
    }
    let id = toid(&cleaned);
    if let Some(hp_ty) = id.strip_prefix("hiddenpower") {
        if !hp_ty.is_empty() {
            if let Some(mid) = dex.moves.id(&id) {
                return dex.moves.get(mid).name.clone();
            }
            let mut chars = hp_ty.chars();
            if let Some(first) = chars.next() {
                return format!("Hidden Power {}{}", first.to_ascii_uppercase(), chars.as_str());
            }
        }
    }
    if let Some(mid) = dex.moves.id(&id) {
        return dex.moves.get(mid).name.clone();
    }
    cleaned
}

fn resolve_item_name(raw: &str, dex: &Dex) -> String {
    let trimmed = raw.trim();
    let id = toid(trimmed);
    if trimmed.is_empty()
        || id.is_empty()
        || id == "noitem"
        || id == "none"
        || trimmed.eq_ignore_ascii_case("no item")
        || trimmed.eq_ignore_ascii_case("(no item)")
    {
        return String::new();
    }
    if let Some(name) = dex.castle_item_display_name(&id) {
        return name.to_string();
    }
    if let Some(iid) = dex.items.id(&id) {
        return dex.items.get(iid).name.clone();
    }
    trimmed.to_string()
}

fn stat_key_from_label(label: &str) -> Option<&'static str> {
    let compact: String = label
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '.')
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match compact.as_str() {
        "hp" => Some("hp"),
        "atk" | "attack" => Some("atk"),
        "def" | "defense" => Some("def"),
        "spa" | "spatk" | "specialattack" | "spc" | "special" => Some("spa"),
        "spd" | "spdef" | "specialdefense" => Some("spd"),
        "spe" | "speed" => Some("spe"),
        _ => None,
    }
}

fn parse_stat_chunk<T: std::str::FromStr>(chunk: &str) -> Option<(T, &'static str)> {
    let trimmed = chunk.trim();
    let split_idx = trimmed.find(|c: char| !c.is_ascii_digit())?;
    let val_str = trimmed[..split_idx].trim();
    let label = trimmed[split_idx..].trim();
    if val_str.is_empty() || label.is_empty() {
        return None;
    }
    let v = val_str.parse::<T>().ok()?;
    let k = stat_key_from_label(label)?;
    Some((v, k))
}

fn strip_prefix_ascii_ci<'a>(line: &'a str, prefix: &str) -> Option<&'a str> {
    let bytes = line.as_bytes();
    let pbytes = prefix.as_bytes();
    if bytes.len() >= pbytes.len() && bytes[..pbytes.len()].eq_ignore_ascii_case(pbytes) {
        // `prefix` is ASCII, so a matching byte prefix always ends on a UTF-8 char boundary.
        Some(&line[pbytes.len()..])
    } else {
        None
    }
}

fn finalize_imported_set(set: &mut PokemonSet, hp_type_override: Option<String>, dex: &Dex) {
    pair_gen2_special_u16(&mut set.evs);
    let evs = set.evs.get_or_insert_with(BTreeMap::new);
    for &k in &STAT_KEYS {
        evs.entry(k.to_string()).or_insert(255);
    }
    pair_gen2_special_u8(&mut set.ivs);
    if let Some(hp_ty) = hp_type_override {
        for mv in &mut set.moves {
            if toid(mv) == "hiddenpower" {
                *mv = resolve_move_name(&format!("Hidden Power {hp_ty}"), dex);
            }
        }
    }
    if set.happiness.is_none() {
        let has_frustration = set.moves.iter().any(|m| toid(m) == "frustration");
        set.happiness = Some(if has_frustration { 0 } else { 255 });
    }
}

/// Parse Pokemon Showdown export `.txt` format into `Vec<PokemonSet>`.
pub fn import_showdown_txt(text: &str, dex: &Dex) -> Result<Vec<PokemonSet>, String> {
    let mut teams: Vec<PokemonSet> = Vec::new();
    let mut cur: Option<PokemonSet> = None;
    let mut hp_type_override: Option<String> = None;

    for (idx, raw_line) in text.lines().enumerate() {
        let cleaned = if idx == 0 {
            raw_line.trim_start_matches('\u{feff}')
        } else {
            raw_line
        };
        let line = cleaned.trim();
        if line.is_empty() || line.starts_with("===") || line.chars().all(|c| c == '-') {
            if let Some(mut set) = cur.take() {
                finalize_imported_set(&mut set, hp_type_override.take(), dex);
                teams.push(set);
            }
            continue;
        }
        if cur.is_none() {
            let (left, item_raw) = match line.rsplit_once(" @ ") {
                Some((l, r)) => (l.trim(), r.trim()),
                None => (line, ""),
            };
            let mut work = left.to_string();
            let mut gender: Option<String> = None;
            if work.ends_with(" (M)") {
                gender = Some("M".to_string());
                work.truncate(work.len() - 4);
            } else if work.ends_with(" (F)") {
                gender = Some("F".to_string());
                work.truncate(work.len() - 4);
            }
            let work = work.trim();
            let (name, species_raw) = if let Some(open) = work.rfind('(') {
                if work.ends_with(')') && open > 0 {
                    let sp = work[open + 1..work.len() - 1].trim();
                    let nick = work[..open].trim();
                    (nick.to_string(), sp.to_string())
                } else {
                    (work.to_string(), work.to_string())
                }
            } else {
                (work.to_string(), work.to_string())
            };
            let species = resolve_species_name(&species_raw, dex);
            let item = resolve_item_name(item_raw, dex);
            cur = Some(PokemonSet {
                name: if name.is_empty() { species.clone() } else { name },
                species,
                item,
                ability: "No Ability".to_string(),
                moves: Vec::new(),
                level: 55,
                evs: None,
                ivs: None,
                happiness: None,
                gender,
            });
            continue;
        }

        let set = cur.as_mut().unwrap();
        if let Some(rest) = strip_prefix_ascii_ci(line, "Level:") {
            let trimmed_lv = rest.trim();
            let lv = trimmed_lv
                .parse::<u8>()
                .ok()
                .filter(|&v| (1..=100).contains(&v))
                .ok_or_else(|| format!("invalid Level `{trimmed_lv}`"))?;
            set.level = lv;
        } else if let Some(rest) = strip_prefix_ascii_ci(line, "Happiness:") {
            let trimmed_h = rest.trim();
            let h = trimmed_h
                .parse::<u8>()
                .map_err(|_| format!("invalid Happiness `{trimmed_h}`"))?;
            set.happiness = Some(h);
        } else if let Some(rest) = strip_prefix_ascii_ci(line, "Hidden Power:") {
            let ty = rest.trim();
            if !ty.is_empty() {
                hp_type_override = Some(ty.to_string());
            }
        } else if let Some(rest) = strip_prefix_ascii_ci(line, "EVs:") {
            let mut map = BTreeMap::new();
            for chunk in rest.split('/') {
                let trimmed = chunk.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let (v, k) = parse_stat_chunk::<u16>(trimmed)
                    .filter(|&(v, _)| v <= 255)
                    .ok_or_else(|| format!("invalid EV `{trimmed}`"))?;
                map.insert(k.to_string(), v);
            }
            if !map.is_empty() {
                set.evs = Some(map);
            }
        } else if let Some(rest) = strip_prefix_ascii_ci(line, "IVs:") {
            let mut map = BTreeMap::new();
            for chunk in rest.split('/') {
                let trimmed = chunk.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let (v, k) = parse_stat_chunk::<u8>(trimmed)
                    .filter(|&(v, _)| v <= 31)
                    .ok_or_else(|| format!("invalid IV `{trimmed}`"))?;
                map.insert(k.to_string(), v);
            }
            if !map.is_empty() {
                set.ivs = Some(map);
            }
        } else if let Some(rest) = line.strip_prefix('-').or_else(|| line.strip_prefix('~')) {
            let mv = resolve_move_name(rest.trim(), dex);
            if !mv.is_empty() {
                set.moves.push(mv);
            }
        }
    }
    if let Some(mut set) = cur.take() {
        finalize_imported_set(&mut set, hp_type_override.take(), dex);
        teams.push(set);
    }
    Ok(teams)
}

/// Encode `PokemonSet`s into Pokemon Showdown's canonical packed team string (`|/utm <packed>`).
pub fn pack_team(sets: &[PokemonSet]) -> String {
    let mut out = Vec::with_capacity(sets.len());
    for s in sets {
        let clean_name: String = s
            .name
            .chars()
            .filter(|&c| c != '|' && c != ']')
            .collect();
        let name = if clean_name.is_empty() || clean_name == s.species {
            String::new()
        } else {
            clean_name
        };
        let species = if name.is_empty() {
            String::new()
        } else {
            toid(&s.species)
        };
        let field0 = if name.is_empty() {
            s.species.clone()
        } else {
            name
        };
        let item = toid(&s.item);
        let ability = String::new();
        let moves = s
            .moves
            .iter()
            .map(|m| toid(m))
            .collect::<Vec<_>>()
            .join(",");
        let nature = String::new();
        let evs = match &s.evs {
            Some(map) => STAT_KEYS
                .iter()
                .map(|k| map.get(*k).copied().unwrap_or(0).to_string())
                .collect::<Vec<_>>()
                .join(","),
            None => "255,255,255,255,255,255".to_string(),
        };
        let gender = match s.gender.as_deref() {
            Some("M") => "M",
            Some("F") => "F",
            _ => "",
        };
        let ivs = match &s.ivs {
            Some(map) => {
                let all_31 = STAT_KEYS
                    .iter()
                    .all(|k| map.get(*k).copied().unwrap_or(31) == 31);
                if all_31 {
                    String::new()
                } else {
                    STAT_KEYS
                        .iter()
                        .map(|k| {
                            let v = map.get(*k).copied().unwrap_or(31);
                            if v == 31 {
                                String::new()
                            } else {
                                v.to_string()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(",")
                }
            }
            None => String::new(),
        };
        let is_gen2_shiny = s.ivs.as_ref().is_some_and(|m| {
            let dv = |k: &str, fb: Option<&str>| -> u8 {
                (m.get(k)
                    .copied()
                    .or_else(|| fb.and_then(|fk| m.get(fk).copied()))
                    .unwrap_or(31)
                    / 2)
                    .min(15)
            };
            let atk = dv("atk", None);
            let def = dv("def", None);
            let spe = dv("spe", None);
            let spc = dv("spa", Some("spd"));
            def == 10 && spe == 10 && spc == 10 && matches!(atk, 2 | 3 | 6 | 7 | 10 | 11 | 14 | 15)
        });
        let shiny = if is_gen2_shiny { "S" } else { "" };
        let level = if s.level == 100 {
            String::new()
        } else {
            s.level.to_string()
        };
        let misc = match s.happiness {
            Some(h) if h != 255 => h.to_string(),
            _ => String::new(),
        };
        out.push(format!(
            "{field0}|{species}|{item}|{ability}|{moves}|{nature}|{evs}|{gender}|{ivs}|{shiny}|{level}|{misc}"
        ));
    }
    out.join("]")
}

/// Decode a Pokemon Showdown packed team string (e.g. from `|nc2000openteam|<packed>`).
pub fn unpack_team(packed: &str, dex: &Dex) -> Result<Vec<PokemonSet>, String> {
    let mut sets = Vec::new();
    for entry in packed.split(']') {
        if entry.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = entry.split('|').collect();
        let f = |idx: usize| -> &str { fields.get(idx).copied().unwrap_or("") };
        let raw_name = f(0).trim();
        let raw_species = if f(1).trim().is_empty() {
            raw_name
        } else {
            f(1).trim()
        };
        let species = resolve_species_name(raw_species, dex);
        let name = if raw_name.is_empty() {
            species.clone()
        } else {
            raw_name.to_string()
        };
        let item = resolve_item_name(f(2), dex);
        let moves: Vec<String> = f(4)
            .split(',')
            .filter(|m| !m.trim().is_empty())
            .map(|m| resolve_move_name(m, dex))
            .collect();
        let evs = if f(6).trim().is_empty() {
            None
        } else {
            let mut map = BTreeMap::new();
            let ev_parts: Vec<&str> = f(6).split(',').collect();
            for (i, k) in STAT_KEYS.iter().enumerate() {
                let v = ev_parts
                    .get(i)
                    .and_then(|s| s.trim().parse::<u16>().ok())
                    .unwrap_or(0);
                map.insert((*k).to_string(), v);
            }
            Some(map)
        };
        let gender = match f(7).trim() {
            "M" => Some("M".to_string()),
            "F" => Some("F".to_string()),
            _ => None,
        };
        let ivs = if f(8).trim().is_empty() {
            None
        } else {
            let mut map = BTreeMap::new();
            let iv_parts: Vec<&str> = f(8).split(',').collect();
            for (i, k) in STAT_KEYS.iter().enumerate() {
                let v = iv_parts
                    .get(i)
                    .and_then(|s| s.trim().parse::<u8>().ok())
                    .unwrap_or(31);
                map.insert((*k).to_string(), v);
            }
            Some(map)
        };
        let level = f(10).trim().parse::<u8>().unwrap_or(100);
        let happiness = f(11)
            .split(',')
            .next()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .or(Some(255));
        sets.push(PokemonSet {
            name,
            species,
            item,
            ability: "No Ability".to_string(),
            moves,
            level,
            evs,
            ivs,
            happiness,
            gender,
        });
    }
    if sets.is_empty() {
        return Err("packed team decoded to zero pokemon".to_string());
    }
    Ok(sets)
}

#[cfg(test)]
mod showdown_import_tests {
    use super::*;

    #[test]
    fn partial_spreads_and_happiness_survive_packing_at_both_set_boundaries() {
        let dex = crate::assets::load_dex();
        let cases = [
            ("EVs: 0 Atk / 7 SpD\n- fRuStRaTiOn", [255, 0, 255, 7, 7, 255], 0),
            ("EVs: 0 SpA\n- Frustration\nHappiness: 255", [255, 255, 255, 0, 0, 255], 255),
            ("Happiness: 0\n- Return", [255; 6], 0),
            ("- Return", [255; 6], 255),
        ];
        for (body, expected_evs, happiness) in cases {
            let subject = format!("Snorlax\n{body}");
            let control = "Mew\nHappiness: 73\n- Frustration";
            for (first, second, slot) in [(&*subject, control, 0), (control, &*subject, 1)] {
                let text = format!("{first}\n  \n\n{second}").replace('\n', "\r\n");
                let imported = import_showdown_txt(&text, &dex).unwrap();
                let decoded = unpack_team(&pack_team(&imported), &dex).unwrap();
                assert_eq!(decoded.len(), 2);
                let set = &decoded[slot];
                let evs = set.evs.as_ref().unwrap();
                assert_eq!(STAT_KEYS.map(|k| evs[k]), expected_evs, "{text}");
                assert_eq!(set.happiness, Some(happiness), "{text}");
                assert_eq!(decoded[1 - slot].happiness, Some(73));
            }
        }
    }
}
