//! Zero-imagination observed human meta-knowledge pool (`observed-meta-v1`).
//!
//! Strictly separates **Knowledge** (verified support of real human builds) from
//! **Belief** (posterior weights):
//! - `observed_teams`: strictly observed partial team evidence (`0..=4` moves,
//!   `Option<item>`, deductive `excluded_items`, `hp_type_mask`, `observed_maxhp`)
//!   activated **only in Tier 2 fallback** (`self.alive.is_empty()`), leaving
//!   consistent Tier-1 `belief-pool` matches 0-ULP untouched.
//! - `verified_sets`: single-match verified 4-move sets enriching Tier-A/Tier-B
//!   species carriers on unseen 6-mon shells.
//! - `observed_cooccurrences`: single-match verified 2–3 move novel combinations
//!   (ZERO padded filler moves) enriching **Tier-B conditional co-occurrence only**
//!   so partial observations generalize across unseen 6-mon shells without ever
//!   fabricating missing slots.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex, MoveId};
use nc2000_engine::rules::{LearnsetPolicy, Ruleset};
use nc2000_engine::state::{Battle, Gender, Pokemon};
use serde::Deserialize;

use crate::belief::{apply_castle_gender_ivs, format_move_legal_at_level_for};
use crate::hp_evidence;
use crate::observe::{ItemObs, MonObs, Observer};

pub const FORMAT: &str = "nc2000-observed-meta";
pub const VERSION: u32 = 1;

pub const EMBEDDED_OBSERVED_META_JSON: &str =
    include_str!("../../../data/observed-meta-v1/observed-meta.json");

#[derive(Clone, Debug, Deserialize)]
pub struct ObservedMonEntry {
    pub species: String,
    pub level: u8,
    #[serde(default)]
    pub gender: String,
    #[serde(default = "default_true")]
    pub has_item: bool,
    #[serde(default)]
    pub revealed_moves: Vec<String>,
    #[serde(default)]
    pub item: Option<String>,
    #[serde(default)]
    pub excluded_items: u16,
    #[serde(default = "default_hp_mask")]
    pub hp_type_mask: u16,
    #[serde(default)]
    pub observed_maxhp: Option<i32>,
}

fn default_true() -> bool {
    true
}

fn default_hp_mask() -> u16 {
    u16::MAX
}

#[derive(Clone, Debug, Deserialize)]
pub struct ObservedTeamEntry {
    pub id: String,
    #[serde(default = "default_one")]
    pub games: usize,
    /// Independent players/sessions contributing to this observed team.
    /// Prevents a single player grinding rematches from inflating global prior weight.
    #[serde(default)]
    pub sessions: Option<usize>,
    #[serde(default)]
    pub matches_pool_shell: bool,
    #[serde(default)]
    pub contradicts_pool: bool,
    pub mons: Vec<ObservedMonEntry>,
}

impl ObservedTeamEntry {
    /// Effective independent-session count for empirical-Bayes shrinkage
    /// (falls back to `games` when `sessions` is omitted in hand-written fixtures).
    pub fn effective_sessions(&self) -> usize {
        self.sessions.unwrap_or(self.games).max(1)
    }
}

fn default_one() -> usize {
    1
}

#[derive(Clone, Debug, Deserialize)]
pub struct VerifiedSetEntry {
    pub species: String,
    pub level: u8,
    #[serde(default)]
    pub gender: String,
    #[serde(default = "default_true")]
    pub has_item: bool,
    pub moves: Vec<String>,
    #[serde(default)]
    pub item: Option<String>,
    #[serde(default = "default_hp_mask")]
    pub hp_type_mask: u16,
    #[serde(default)]
    pub observed_maxhp: Option<i32>,
    #[serde(default = "default_one")]
    pub games: usize,
    #[serde(default)]
    pub sessions: Option<usize>,
    #[serde(default)]
    pub novel_to_bp3: bool,
}

/// Strictly single-match 2- or 3-move novel combination (zero padded moves)
/// used exclusively in Tier-B conditional move co-occurrence.
#[derive(Clone, Debug, Deserialize)]
pub struct ObservedCooccurrenceEntry {
    pub species: String,
    pub level: u8,
    #[serde(default)]
    pub gender: String,
    #[serde(default = "default_true")]
    pub has_item: bool,
    pub moves: Vec<String>,
    #[serde(default)]
    pub item: Option<String>,
    #[serde(default = "default_hp_mask")]
    pub hp_type_mask: u16,
    #[serde(default)]
    pub observed_maxhp: Option<i32>,
    #[serde(default = "default_one")]
    pub games: usize,
    #[serde(default)]
    pub sessions: Option<usize>,
}

#[derive(Deserialize)]
struct RawObservedMeta {
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    version: Option<u32>,
    #[serde(default)]
    observed_teams: Vec<ObservedTeamEntry>,
    #[serde(default)]
    verified_sets: Vec<VerifiedSetEntry>,
    #[serde(default)]
    observed_cooccurrences: Vec<ObservedCooccurrenceEntry>,
}

/// Cached carrier record synthesized from a strictly verified single-match entry.
/// When `item_unknown == true`, `set.item` is `"?"` (sentinel whose `toid` is empty)
/// and `Belief` fills the held item dynamically from the species item distribution
/// + Item Clause rather than assuming a fabricated item.
#[derive(Clone, Debug)]
pub(crate) struct VerifiedCarrier {
    pub set: PokemonSet,
    pub weight: f64,
    pub item_unknown: bool,
}

pub struct ObservedMetaPool {
    observed_teams: Vec<ObservedTeamEntry>,
    verified_sets: Vec<VerifiedSetEntry>,
    observed_cooccurrences: Vec<ObservedCooccurrenceEntry>,
    castle_carriers: OnceLock<Vec<VerifiedCarrier>>,
    ps_carriers: OnceLock<Vec<VerifiedCarrier>>,
    castle_cooc_carriers: OnceLock<Vec<VerifiedCarrier>>,
    ps_cooc_carriers: OnceLock<Vec<VerifiedCarrier>>,
}

impl std::fmt::Debug for ObservedMetaPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObservedMetaPool")
            .field("observed_teams", &self.observed_teams.len())
            .field("verified_sets", &self.verified_sets.len())
            .field("observed_cooccurrences", &self.observed_cooccurrences.len())
            .finish()
    }
}

fn parse_gender(raw: &str) -> Gender {
    match raw {
        "M" => Gender::M,
        "F" => Gender::F,
        _ => Gender::N,
    }
}

fn explicit_hp_bit(dex: &Dex, mv_id: MoveId) -> Option<u16> {
    let key = dex.moves.key(mv_id);
    if key != "hiddenpower" && key.starts_with("hiddenpower") {
        let ty = dex.moves.get(mv_id).move_type.as_str();
        hp_evidence::TYPES
            .iter()
            .position(|t| *t == ty)
            .map(|idx| 1u16 << idx)
    } else {
        None
    }
}

fn default_max_evs() -> BTreeMap<String, u16> {
    ["hp", "atk", "def", "spa", "spd", "spe"]
        .into_iter()
        .map(|k| (k.to_string(), 255u16))
        .collect()
}

fn extract_ivs_map(p: &Pokemon) -> BTreeMap<String, u8> {
    const KEYS: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];
    KEYS.iter()
        .enumerate()
        .map(|(i, &k)| (k.to_string(), p.set_ivs[i].clamp(0, 31) as u8))
        .collect()
}

fn extract_evs_map(p: &Pokemon) -> BTreeMap<String, u16> {
    const KEYS: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];
    KEYS.iter()
        .enumerate()
        .map(|(i, &k)| (k.to_string(), p.set_evs[i].clamp(0, 255) as u16))
        .collect()
}

fn pokemon_hp_type_bit(dex: &Dex, p: &Pokemon) -> Option<u16> {
    let ty = dex.type_name(p.base_hp_type);
    hp_evidence::TYPES
        .iter()
        .position(|t| *t == ty)
        .map(|idx| 1u16 << idx)
}

/// Check that `(species, level, gender, hp_mask, observed_maxhp)` is physically
/// realizable by the engine (rejects impossible max HP like 9999 or inconsistent
/// gender/HP combinations).
fn maxhp_is_physically_realizable(
    dex: &Dex,
    sp_id: nc2000_engine::dex::SpeciesId,
    level: u8,
    gender: Gender,
    hp_mask: u16,
    has_hp_move: bool,
    obs_hp: i32,
    ruleset: Ruleset,
) -> bool {
    let sp_data = dex.species.get(sp_id);
    let mut set = PokemonSet {
        name: sp_data.name.clone(),
        species: sp_data.name.clone(),
        item: String::new(),
        ability: "No Ability".to_string(),
        moves: vec![if has_hp_move {
            "hiddenpower".to_string()
        } else {
            "tackle".to_string()
        }],
        evs: Some(default_max_evs()),
        gender: Some(match gender {
            Gender::M => "M".to_string(),
            Gender::F => "F".to_string(),
            Gender::N => "N".to_string(),
        }),
        ivs: None,
        level,
        happiness: Some(255),
    };
    apply_castle_gender_ivs(dex, &mut set, gender, Ruleset::castle_free());
    let Ok(built) = Battle::from_fixture_with_ruleset(
        dex,
        "1,2,3,4",
        std::slice::from_ref(&set),
        std::slice::from_ref(&set),
        ruleset,
    ) else {
        return false;
    };
    let mon = &built.sides[0].roster[0];
    let check_mon = |p: &Pokemon| {
        p.base_maxhp == obs_hp
            && p.gender == gender
            && (!has_hp_move || pokemon_hp_type_bit(dex, p).is_some_and(|bit| hp_mask & bit != 0))
    };
    if check_mon(mon) {
        return true;
    }
    hp_evidence::project_deterministic_with_maxhp(dex, mon, gender, hp_mask, Some(obs_hp))
        .is_some_and(|proj| check_mon(&proj))
}

impl ObservedTeamEntry {
    /// Materialize this strictly-observed partial record into an `Observer` for
    /// contradiction-checked merging via `Observer::merge_prior_match`.
    /// Returns `None` if any species/move/item/HP/maxHP fact is invalid or illegal
    /// under `ruleset`.
    pub fn to_observer(&self, dex: &Dex, side: usize, ruleset: Ruleset) -> Option<Observer> {
        if self.mons.is_empty() {
            return None;
        }
        let mut mons = Vec::with_capacity(self.mons.len());
        for m in &self.mons {
            if !(1..=100).contains(&m.level) {
                return None;
            }
            let sp_id = dex.species.id(&toid(&m.species))?;
            let sp_key = dex.species.key(sp_id);
            let gender = parse_gender(&m.gender);

            // Deduplicate moves by canonical base move (generic + typed HP count as 1 slot;
            // conflicting typed HPs are rejected).
            let mut revealed_moves: Vec<MoveId> = Vec::with_capacity(m.revealed_moves.len());
            let mut explicit_hp_mask = u16::MAX;
            for raw_mv in &m.revealed_moves {
                let mv_key = toid(raw_mv);
                if !format_move_legal_at_level_for(sp_key, &mv_key, m.level, ruleset) {
                    return None;
                }
                let mv_id = dex.moves.id(&mv_key)?;
                let is_hp = dex.moves.key(mv_id).starts_with("hiddenpower");
                if let Some(bit) = explicit_hp_bit(dex, mv_id) {
                    explicit_hp_mask &= bit;
                    if explicit_hp_mask == 0 {
                        return None;
                    }
                }
                if is_hp {
                    if let Some(pos) = revealed_moves
                        .iter()
                        .position(|&existing| dex.moves.key(existing).starts_with("hiddenpower"))
                    {
                        if dex.moves.key(revealed_moves[pos]) == "hiddenpower" {
                            revealed_moves[pos] = mv_id;
                        } else if dex.moves.key(mv_id) != "hiddenpower"
                            && revealed_moves[pos] != mv_id
                        {
                            return None;
                        }
                    } else {
                        revealed_moves.push(mv_id);
                    }
                } else if !revealed_moves.contains(&mv_id) {
                    revealed_moves.push(mv_id);
                }
            }
            if revealed_moves.len() > 4 {
                return None;
            }

            let has_item_str = m.item.as_deref().is_some_and(|s| !s.trim().is_empty());
            if !m.has_item && has_item_str {
                // Contradiction: preview shows itemless, yet a held item is claimed.
                return None;
            }
            let orig_item = if !m.has_item {
                Some(None)
            } else if let Some(raw_it) = m.item.as_deref().filter(|s| !s.trim().is_empty()) {
                let iid = dex.items.id(&toid(raw_it))?;
                Some(Some(iid))
            } else {
                None
            };

            let mut hp_mask = m.hp_type_mask & explicit_hp_mask;
            if hp_mask == 0 {
                return None;
            }
            let has_hp_move = revealed_moves
                .iter()
                .any(|&mid| dex.moves.key(mid).starts_with("hiddenpower"));
            if hp_mask != u16::MAX && revealed_moves.len() == 4 && !has_hp_move {
                // Contradiction: 4 known non-HP moves cannot carry a Hidden Power evidence mask.
                return None;
            }
            if hp_mask != u16::MAX {
                let gender_mask = hp_evidence::possible_types(dex, sp_id, gender);
                hp_mask &= gender_mask;
                if hp_mask == 0 {
                    return None;
                }
            }
            if let Some(obs_hp) = m.observed_maxhp {
                if !maxhp_is_physically_realizable(
                    dex,
                    sp_id,
                    m.level,
                    gender,
                    hp_mask,
                    has_hp_move || hp_mask != u16::MAX,
                    obs_hp,
                    ruleset,
                ) {
                    return None;
                }
            }

            mons.push(MonObs {
                species: sp_id,
                level: m.level,
                gender,
                name: String::new(),
                preview_has_item: m.has_item,
                revealed_moves,
                hp_type_mask: hp_mask,
                item: ItemObs::from_parts(orig_item, None, false),
                excluded_items: m.excluded_items,
                appeared: false,
                observed_maxhp: m.observed_maxhp,
                sketch_overlay: None,
            });
        }
        let obs = Observer::from_mons_with_ruleset(side, mons, ruleset);
        obs.has_set_evidence().then_some(obs)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_verified_carrier(
    dex: &Dex,
    ruleset: Ruleset,
    species: &str,
    level: u8,
    gender_raw: &str,
    has_item: bool,
    raw_moves: &[String],
    min_moves: usize,
    max_moves: usize,
    raw_item: Option<&str>,
    raw_hp_mask: u16,
    observed_maxhp: Option<i32>,
    eff_sessions: usize,
) -> Option<VerifiedCarrier> {
    if raw_moves.len() < min_moves || raw_moves.len() > max_moves || !(1..=100).contains(&level) {
        return None;
    }
    let sp_id = dex.species.id(&toid(species))?;
    let sp_data = dex.species.get(sp_id);
    let sp_key = dex.species.key(sp_id);
    let gender = parse_gender(gender_raw);

    // Enforce strictly distinct canonical base moves (no case duplicates or
    // generic+typed Hidden Power duplicates).
    let mut moves: Vec<String> = Vec::with_capacity(raw_moves.len());
    let mut seen_base: Vec<String> = Vec::with_capacity(raw_moves.len());
    let mut explicit_hp_mask = u16::MAX;
    for raw_mv in raw_moves {
        let key = toid(raw_mv);
        if key.is_empty() || !format_move_legal_at_level_for(sp_key, &key, level, ruleset) {
            return None;
        }
        let mv_id = dex.moves.id(&key)?;
        let base = if key.starts_with("hiddenpower") {
            "hiddenpower".to_string()
        } else {
            key.clone()
        };
        if seen_base.contains(&base) {
            return None;
        }
        if let Some(bit) = explicit_hp_bit(dex, mv_id) {
            explicit_hp_mask &= bit;
            if explicit_hp_mask == 0 {
                return None;
            }
        }
        seen_base.push(base);
        moves.push(key);
    }
    if moves.len() < min_moves || moves.len() > max_moves {
        return None;
    }

    let has_hp_move = moves.iter().any(|m| m.starts_with("hiddenpower"));
    let mut hp_mask = raw_hp_mask & explicit_hp_mask;
    if hp_mask == 0 {
        return None;
    }
    if moves.len() == 4 && !has_hp_move && hp_mask != u16::MAX {
        return None;
    }
    if hp_mask != u16::MAX {
        hp_mask &= hp_evidence::possible_types(dex, sp_id, gender);
        if hp_mask == 0 {
            return None;
        }
    }

    // Only narrow generic "hiddenpower" to typed move when hp_mask proves a single type.
    if hp_mask.count_ones() == 1 {
        let idx = hp_mask.trailing_zeros() as usize;
        if let Some(&ty_name) = hp_evidence::TYPES.get(idx) {
            let typed = format!("hiddenpower{}", ty_name.to_ascii_lowercase());
            if dex.moves.id(&typed).is_some() {
                for mv in &mut moves {
                    if mv == "hiddenpower" {
                        *mv = typed.clone();
                    }
                }
            }
        }
    }

    let has_item_str = raw_item.is_some_and(|s| !s.trim().is_empty());
    if !has_item && has_item_str {
        return None;
    }
    let item_unknown = has_item && !has_item_str;
    let item = if !has_item {
        String::new()
    } else if item_unknown {
        // Sentinel unknown-item tag (toid("?") == "") so Belief distinguishes
        // unrevealed items from true itemless sets and fills them dynamically
        // via the species item distribution + Item Clause.
        "?".to_string()
    } else {
        let iid = dex.items.id(&toid(raw_item.unwrap_or("")))?;
        dex.items.key(iid).to_string()
    };

    let gender_opt = match gender {
        Gender::M => Some("M".to_string()),
        Gender::F => Some("F".to_string()),
        Gender::N => Some("N".to_string()),
    };

    // Construct via the real engine + exact Gen 2 gender/HP/maxHP projection so
    // the cached carrier's IVs and EVs match engine physics bit-for-bit.
    let mut probe_set = PokemonSet {
        name: sp_data.name.clone(),
        species: sp_data.name.clone(),
        item: if item_unknown {
            String::new()
        } else {
            item.clone()
        },
        ability: "No Ability".to_string(),
        moves: moves.clone(),
        evs: Some(default_max_evs()),
        gender: gender_opt.clone(),
        ivs: None,
        level,
        happiness: Some(255),
    };
    apply_castle_gender_ivs(dex, &mut probe_set, gender, Ruleset::castle_free());

    let built = Battle::from_fixture_with_ruleset(
        dex,
        "1,2,3,4",
        std::slice::from_ref(&probe_set),
        std::slice::from_ref(&probe_set),
        ruleset,
    )
    .ok()?;
    let mut mon = built.sides[0].roster[0].clone();

    let needs_proj = mon.gender != gender
        || observed_maxhp.is_some_and(|m| mon.base_maxhp != m)
        || (has_hp_move
            && hp_mask != u16::MAX
            && !pokemon_hp_type_bit(dex, &mon).is_some_and(|bit| hp_mask & bit != 0));
    if needs_proj {
        let mut proj_input = mon.clone();
        if has_hp_move {
            if let Some(generic_hp) = dex.moves.id("hiddenpower") {
                for slot in &mut proj_input.base_move_slots {
                    if dex.moves.key(slot.id).starts_with("hiddenpower") {
                        slot.id = generic_hp;
                    }
                }
                proj_input.move_slots = proj_input.base_move_slots;
            }
        }
        if let Some(projected) = hp_evidence::project_deterministic_with_maxhp(
            dex,
            &proj_input,
            gender,
            hp_mask,
            observed_maxhp,
        ) {
            mon = projected;
        }
    }

    let final_set = PokemonSet {
        name: sp_data.name.clone(),
        species: sp_data.name.clone(),
        item,
        ability: "No Ability".to_string(),
        moves,
        evs: Some(extract_evs_map(&mon)),
        gender: gender_opt,
        ivs: Some(extract_ivs_map(&mon)),
        level,
        happiness: Some(255),
    };

    // Round-trip physical verification against the engine.
    let mut verify_set = final_set.clone();
    if item_unknown {
        verify_set.item.clear();
    }
    let verified_b = Battle::from_fixture_with_ruleset(
        dex,
        "1,2,3,4",
        std::slice::from_ref(&verify_set),
        std::slice::from_ref(&verify_set),
        ruleset,
    )
    .ok()?;
    let vp = &verified_b.sides[0].roster[0];
    if vp.gender != gender {
        return None;
    }
    if let Some(expected_hp) = observed_maxhp {
        if vp.base_maxhp != expected_hp {
            return None;
        }
    }
    if has_hp_move
        && hp_mask != u16::MAX
        && !pokemon_hp_type_bit(dex, vp).is_some_and(|bit| hp_mask & bit != 0)
    {
        return None;
    }

    // Tempered session-based prior weight (independent players/sessions, never raw rematch count).
    let weight = 0.25 * (1.0 + (eff_sessions.max(1) as f64).ln()).min(2.0);
    Some(VerifiedCarrier {
        set: final_set,
        weight,
        item_unknown,
    })
}

impl VerifiedSetEntry {
    fn to_carrier(&self, dex: &Dex, ruleset: Ruleset) -> Option<VerifiedCarrier> {
        let eff_sessions = self.sessions.unwrap_or(self.games).max(1);
        build_verified_carrier(
            dex,
            ruleset,
            &self.species,
            self.level,
            &self.gender,
            self.has_item,
            &self.moves,
            4,
            4,
            self.item.as_deref(),
            self.hp_type_mask,
            self.observed_maxhp,
            eff_sessions,
        )
    }
}

impl ObservedCooccurrenceEntry {
    fn to_carrier(&self, dex: &Dex, ruleset: Ruleset) -> Option<VerifiedCarrier> {
        let eff_sessions = self.sessions.unwrap_or(self.games).max(1);
        build_verified_carrier(
            dex,
            ruleset,
            &self.species,
            self.level,
            &self.gender,
            self.has_item,
            &self.moves,
            2,
            3,
            self.item.as_deref(),
            self.hp_type_mask,
            self.observed_maxhp,
            eff_sessions,
        )
    }
}

impl ObservedMetaPool {
    pub fn empty() -> Arc<Self> {
        Arc::new(Self {
            observed_teams: Vec::new(),
            verified_sets: Vec::new(),
            observed_cooccurrences: Vec::new(),
            castle_carriers: OnceLock::new(),
            ps_carriers: OnceLock::new(),
            castle_cooc_carriers: OnceLock::new(),
            ps_cooc_carriers: OnceLock::new(),
        })
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let raw: RawObservedMeta = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if let Some(fmt) = raw.format.as_deref() {
            if toid(fmt) != toid(FORMAT) {
                return Err(format!(
                    "unsupported observed-meta format {fmt:?} (expected {FORMAT:?})"
                ));
            }
        }
        if let Some(ver) = raw.version {
            if ver != VERSION {
                return Err(format!(
                    "unsupported observed-meta version {ver} (expected {VERSION})"
                ));
            }
        }
        Ok(Self {
            observed_teams: raw.observed_teams,
            verified_sets: raw.verified_sets,
            observed_cooccurrences: raw.observed_cooccurrences,
            castle_carriers: OnceLock::new(),
            ps_carriers: OnceLock::new(),
            castle_cooc_carriers: OnceLock::new(),
            ps_cooc_carriers: OnceLock::new(),
        })
    }

    pub fn embedded() -> Arc<Self> {
        static EMBEDDED: OnceLock<Arc<ObservedMetaPool>> = OnceLock::new();
        EMBEDDED
            .get_or_init(|| {
                Arc::new(
                    Self::from_json(EMBEDDED_OBSERVED_META_JSON)
                        .expect("embedded observed-meta-v1/observed-meta.json must parse"),
                )
            })
            .clone()
    }

    pub fn is_empty(&self) -> bool {
        self.observed_teams.is_empty()
            && self.verified_sets.is_empty()
            && self.observed_cooccurrences.is_empty()
    }

    pub fn observed_teams(&self) -> &[ObservedTeamEntry] {
        &self.observed_teams
    }

    pub fn verified_sets(&self) -> &[VerifiedSetEntry] {
        &self.verified_sets
    }

    pub fn observed_cooccurrences(&self) -> &[ObservedCooccurrenceEntry] {
        &self.observed_cooccurrences
    }

    pub(crate) fn verified_carriers_for(&self, dex: &Dex, ruleset: Ruleset) -> &[VerifiedCarrier] {
        let slot = if ruleset.learnset_policy() == LearnsetPolicy::CastleJpEvents {
            &self.castle_carriers
        } else {
            &self.ps_carriers
        };
        slot.get_or_init(|| {
            let eff_ruleset = if ruleset.learnset_policy() == LearnsetPolicy::CastleJpEvents {
                Ruleset::castle_free()
            } else {
                Ruleset::PsStadium2
            };
            self.verified_sets
                .iter()
                .filter_map(|v| v.to_carrier(dex, eff_ruleset))
                .collect()
        })
    }

    pub(crate) fn cooccurrence_carriers_for(
        &self,
        dex: &Dex,
        ruleset: Ruleset,
    ) -> &[VerifiedCarrier] {
        let slot = if ruleset.learnset_policy() == LearnsetPolicy::CastleJpEvents {
            &self.castle_cooc_carriers
        } else {
            &self.ps_cooc_carriers
        };
        slot.get_or_init(|| {
            let eff_ruleset = if ruleset.learnset_policy() == LearnsetPolicy::CastleJpEvents {
                Ruleset::castle_free()
            } else {
                Ruleset::PsStadium2
            };
            self.observed_cooccurrences
                .iter()
                .filter_map(|v| v.to_carrier(dex, eff_ruleset))
                .collect()
        })
    }
}
