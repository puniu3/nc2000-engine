//! Engine-agnostic thinking-brain boundary for the Gym Leader's Castle appliance.
//!
//! Zero dependency on `nc2000-engine` or `nc2000-bot`: all Castle wire transport,
//! polling FSM, Discord integration, rematch history lookup, and session orchestration
//! communicate with the battle engine exclusively through [`CastleBrain`],
//! [`CastleBrainFactory`], and [`OwnTrackerView`].

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use castle_wire::{
    decode_llog, decode_preview, norm_trainer_compare, LlogOptions, PreviewMon, TeamSlotSpec, Vocab,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Build/policy metadata surfaced by the active brain for Discord presence,
/// profile descriptions, `--version`, and decision provenance logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrainMetadata {
    pub policy_epoch: &'static str,
    pub castle_policy_epoch: &'static str,
}

/// Engine-agnostic team member specification shared between the Castle shell,
/// `PD0` cookie encoding, and any [`CastleBrain`] implementation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CastleMonSpec {
    #[serde(default)]
    pub name: String,
    pub species: String,
    #[serde(default)]
    pub item: String,
    #[serde(default)]
    pub ability: String,
    #[serde(default)]
    pub moves: Vec<String>,
    #[serde(default = "default_level")]
    pub level: u8,
    #[serde(default)]
    pub evs: Option<BTreeMap<String, u16>>,
    #[serde(default)]
    pub ivs: Option<BTreeMap<String, u8>>,
    #[serde(default)]
    pub happiness: Option<u8>,
    #[serde(default)]
    pub gender: Option<String>,
}

fn default_level() -> u8 {
    50
}

impl CastleMonSpec {
    pub fn to_team_slot_spec(&self) -> TeamSlotSpec {
        TeamSlotSpec {
            name: self.name.clone(),
            species: self.species.clone(),
            level: self.level,
            item: self.item.clone(),
            moves: self.moves.clone(),
            ivs: self
                .ivs
                .as_ref()
                .map(|m| m.iter().map(|(k, &v)| (k.clone(), v)).collect()),
            evs: self
                .evs
                .as_ref()
                .map(|m| m.iter().map(|(k, &v)| (k.clone(), v)).collect()),
        }
    }
}

/// Read-only view of our own tracked battle state needed by `castle::bridge`
/// to reconstruct `|request|` JSON when Castle HTML masks status (`●`), hides
/// toxic vs poison, or presents `Value="A"` auto-moves.
pub trait OwnTrackerView {
    fn mon_fainted(&self, my_side: usize, slot: usize) -> bool;
    fn side_active_slot(&self, my_side: usize) -> Option<usize>;
    /// Canonical Showdown status code (`""`, `"slp"`, `"par"`, `"frz"`, `"brn"`, `"psn"`, `"tox"`, `"fnt"`).
    fn mon_status_str(&self, my_side: usize, slot: usize) -> &'static str;
    fn mon_is_transformed(&self, my_side: usize, slot: usize) -> bool;
    fn own_active_auto_move(&self) -> Option<String>;
}

/// Result of one preview or battle search step from a [`CastleBrain`].
#[derive(Clone, Debug, Default)]
pub struct BrainDecision {
    pub choice: Option<String>,
    pub iterations: u32,
    pub root_policy: Option<Value>,
    pub belief_info: Option<Value>,
    /// Non-`None` when the brain fell back (e.g. out-of-scope move or search unavailable).
    pub fallback: Option<String>,
}

/// Pure wire-level rematch history extracted from local `matches.jsonl*` + `llog/*.html`
/// without depending on any specific battle engine or observer type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RematchHistory {
    pub side: usize,
    pub ruleset_id: String,
    pub llog_lines: Vec<String>,
}

/// Pluggable per-match thinking backend consumed by [`crate::castle::session::CastleSession`].
pub trait CastleBrain {
    fn push_line(&mut self, line: &str);
    fn tracker_view(&self) -> &dyn OwnTrackerView;
    fn on_request(&mut self, req_json: &str) -> Result<bool, String>;
    fn step_preview(&mut self, preview_iters: u32) -> Result<BrainDecision, String>;
    fn step_battle(&mut self, adaptive: bool, battle_iters: u32) -> Result<BrainDecision, String>;
    fn belief_info(&self) -> Option<Value>;
    fn set_lturn(&mut self, lturn: u16);
    fn ruleset_id(&self) -> String;
    fn set_rematch_history(&mut self, history: &RematchHistory);
}

/// Factory that instantiates fresh per-game / rebuilt [`CastleBrain`] instances.
pub trait CastleBrainFactory: Send + Sync {
    fn create_brain(
        &self,
        my_side: usize,
        own_sets: &[CastleMonSpec],
        lturn: u16,
        seed: u64,
        rematch: Option<&RematchHistory>,
    ) -> Box<dyn CastleBrain>;

    fn ruleset_id_for_lturn(&self, lturn: u16) -> String;
}

/// Lightweight, engine-independent SplitMix64 PRNG for session/team draws.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

/// True iff two opponent preview rosters represent the exact same public shell
/// multiset `(species_id, level, gender, item_flag)`, independent of slot order.
pub fn preview_shell_matches(a: &[PreviewMon], b: &[PreviewMon]) -> bool {
    if a.is_empty() || a.len() != b.len() {
        return false;
    }
    let mut used = vec![false; b.len()];
    for cur in a {
        let Some(pos) = b.iter().enumerate().position(|(j, pm)| {
            !used[j]
                && pm.species_id == cur.species_id
                && pm.level == cur.level
                && pm.gender == cur.gender
                && pm.item_flag == cur.item_flag
        }) else {
            return false;
        };
        used[pos] = true;
    }
    true
}

/// Scan `matches.jsonl` (and rotated `.1`, `.2`) newest-first for the latest prior match
/// against `foe_name` whose opponent preview shell matches `current_opp_mons`, scanning
/// across at most 8 distinct newer shells and treating an unreadable/invalid log for a
/// matching trainer row as a barrier.
///
/// Uses only `castle-wire` (zero battle-engine dependency).
pub fn find_latest_rematch_history(
    root: &Path,
    foe_name: &str,
    current_opp_mons: &[PreviewMon],
) -> Option<RematchHistory> {
    let foe = norm_trainer_compare(foe_name);
    if foe.is_empty() || current_opp_mons.is_empty() {
        return None;
    }

    let logs = ["matches.jsonl", "matches.jsonl.1", "matches.jsonl.2"].map(|file| {
        std::cell::LazyCell::new(move || fs::read_to_string(root.join(file)).unwrap_or_default())
    });

    let mut seen_shells: Vec<Vec<PreviewMon>> = Vec::new();

    for raw in &logs {
        for line in raw.lines().rev() {
            let Ok(entry) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(entry_foe) = entry.get("foe").and_then(Value::as_str) else {
                continue;
            };
            if norm_trainer_compare(entry_foe) != foe {
                continue;
            }

            // Matching trainer row: an unreadable or invalid LLOG is a hard barrier
            // because it could be a newer copy of the shell we are looking for.
            let Some((opp_mons, html, preview, side, ruleset_id)) =
                read_rematch_candidate(root, &foe, &entry)
            else {
                return None;
            };

            if preview_shell_matches(current_opp_mons, &opp_mons) {
                let llog =
                    decode_llog(&html, Some(&preview), &LlogOptions::default(), Vocab::shared())
                        .ok()?;
                return Some(RematchHistory {
                    side,
                    ruleset_id,
                    llog_lines: llog.lines,
                });
            }

            if !seen_shells
                .iter()
                .any(|prior| preview_shell_matches(prior, &opp_mons))
            {
                seen_shells.push(opp_mons);
                if seen_shells.len() == 8 {
                    return None;
                }
            }
        }
    }

    None
}

fn read_rematch_candidate(
    root: &Path,
    foe: &str,
    entry: &Value,
) -> Option<(Vec<PreviewMon>, String, castle_wire::PreviewRoster, usize, String)> {
    let rel = entry.get("llog_file")?.as_str()?;
    if !rel.starts_with("llog/") || rel.contains("..") {
        return None;
    }
    let side = usize::try_from(entry.get("side")?.as_u64()?).ok()?;
    let ruleset_id = entry
        .get("ruleset")
        .and_then(Value::as_str)
        .unwrap_or("castle-free")
        .to_string();
    let html = fs::read_to_string(root.join(rel)).ok()?;
    let preview = decode_preview(&html, Vocab::shared()).ok()?;
    let (opponent, opp_mons) = match side {
        0 => (&preview.p2_name, preview.p2_mons.clone()),
        1 => (&preview.p1_name, preview.p1_mons.clone()),
        _ => return None,
    };
    if norm_trainer_compare(opponent) != foe {
        return None;
    }
    Some((opp_mons, html, preview, side, ruleset_id))
}
