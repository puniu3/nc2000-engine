//! Scenario-driven live & dry-run Castle fuzzer with `RecordingTransport` and 4-way oracle.
//!
//! Safety-first design:
//!   - Defaults to `--dry-run` (offline validation of all scenario decks + `RecordingTransport`
//!     + 4-way cross-check oracle over captured `castle_live_v1` HTMLs, ZERO network I/O).
//!   - Requires explicit `--live` to touch a real PBS room, enforces polite pacing
//!     (`--poll-ms >= 1000`, `--cooldown-sec >= 5`, single room only, `mode=host` so
//!     occupied rooms abort immediately without disturbing anyone, and `ACTION=TAIJOU`
//!     withdrawal on watchdog timeout or abort).
//!
//! Usage:
//!   # Offline dry-run (default, zero network I/O):
//!   cargo run -p nc2000-bot-cli --example live_castle_fuzz
//!
//!   # Polite live scenario fuzzing on a dedicated empty room (explicit opt-in):
//!   cargo run --release -p nc2000-bot-cli --example live_castle_fuzz -- \
//!     --live --room N --games 2 --scenario all --poll-ms 1200 --log-dir /tmp/castle-live-fuzz

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use castle_wire::{
    commit_action, decode_llog, decode_page, decode_pdat, decode_preview, structural_fingerprint,
    ActionCommit, HttpWire, LlogCursor, LlogOptions, OptionKind, OptionStatus, PageState,
    RoomContext, RoomUrl, TurnPhase, Vocab,
};
use nc2000_bot::import::ProtocolTracker;
use nc2000_bot_cli::assets::{load_dex, load_learnsets, sha256_hex, utc_now_iso};
use nc2000_bot_cli::castle::session::first_legal_pick;
use nc2000_bot_cli::castle::transport::{prepare_castle_team, CastleTransport, PbsTcpTransport};
use nc2000_bot_cli::castle::{run_with_transport, CastleArgs};
use nc2000_bot_cli::logger::append_jsonl;
use nc2000_bot_cli::teams::{embedded_v5_pool, import_showdown_txt};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::Dex;
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::Status;
use nc2000_engine::validate::Learnsets;
use serde_json::{json, Value};

const MIN_LIVE_POLL_MS: u64 = 1000;
const MIN_LIVE_COOLDOWN_SEC: u64 = 5;

#[derive(Clone, Debug)]
struct RecordedExchange {
    seq: usize,
    method: String,
    url: String,
    req_body_redacted: String,
    status_code: u16,
    location: String,
    html: String,
    html_file: String,
    page_tag: String,
    page_fingerprint: String,
}

/// Transparent `CastleTransport` wrapper that records every wire exchange (redacting `PASS`)
/// to `<capture_root>/transcript.jsonl` + `<capture_root>/captures/seq_XXXX.html`.
struct RecordingTransport<T> {
    inner: T,
    side_label: String,
    room_url: RoomUrl,
    capture_root: PathBuf,
    records: Vec<RecordedExchange>,
}

impl<T: CastleTransport> RecordingTransport<T> {
    fn new(inner: T, side_label: impl Into<String>, room_url: RoomUrl, capture_root: PathBuf) -> Self {
        let _ = fs::create_dir_all(capture_root.join("captures"));
        Self {
            inner,
            side_label: side_label.into(),
            room_url,
            capture_root,
            records: Vec::new(),
        }
    }

    fn record(
        &mut self,
        method: &str,
        url: &str,
        req_body: &str,
        wire: &HttpWire,
        elapsed_ms: u128,
    ) {
        let seq = self.records.len();
        let rel_file = format!("captures/seq_{seq:04}.html");
        let _ = fs::write(self.capture_root.join(&rel_file), &wire.html);
        let (page_tag, page_fingerprint) = if url.contains("ACTION=PDAT") {
            ("companion_pdat".to_string(), "companion_pdat".to_string())
        } else if url.contains("ACTION=LLOG") {
            ("companion_llog".to_string(), "companion_llog".to_string())
        } else {
            let req_url = RoomUrl::parse(url).unwrap_or_else(|_| self.room_url.clone());
            let page = decode_page(wire, &req_url, Vocab::shared());
            let fp = structural_fingerprint(wire, &req_url, Vocab::shared());
            (page_state_tag(&page), fp)
        };
        let redacted = redact_pass_in_form(req_body);
        let cookie_names: Vec<&str> = wire
            .set_cookies
            .iter()
            .filter_map(|c| c.split('=').next().map(str::trim))
            .filter(|n| !n.is_empty())
            .collect();
        let _ = append_jsonl(
            &self.capture_root.join("transcript.jsonl"),
            &json!({
                "seq": seq,
                "ts": utc_now_iso(),
                "side": self.side_label,
                "method": method,
                "url": url,
                "req_body": redacted,
                "status_code": wire.status_code,
                "location": wire.location,
                "set_cookies_count": wire.set_cookies.len(),
                "set_cookie_names": cookie_names,
                "html_sha256": sha256_hex(wire.html.as_bytes()),
                "html_file": rel_file,
                "page": page_tag,
                "page_fingerprint": page_fingerprint,
                "elapsed_ms": elapsed_ms,
            }),
        );
        self.records.push(RecordedExchange {
            seq,
            method: method.to_string(),
            url: url.to_string(),
            req_body_redacted: redacted,
            status_code: wire.status_code,
            location: wire.location.clone(),
            html: wire.html.clone(),
            html_file: rel_file,
            page_tag,
            page_fingerprint,
        });
    }
}

impl<T: CastleTransport> CastleTransport for RecordingTransport<T> {
    fn set_cookie(&mut self, url_str: &str, name: &str, value: &str) -> Result<(), String> {
        self.inner.set_cookie(url_str, name, value)
    }

    fn get(&mut self, url_str: &str) -> Result<HttpWire, String> {
        let t0 = Instant::now();
        let wire = self.inner.get(url_str)?;
        self.record("GET", url_str, "", &wire, t0.elapsed().as_millis());
        Ok(wire)
    }

    fn post_raw(
        &mut self,
        url_str: &str,
        body: &str,
        max_attempts: u32,
    ) -> Result<HttpWire, String> {
        let t0 = Instant::now();
        let wire = self.inner.post_raw(url_str, body, max_attempts)?;
        self.record("POST", url_str, body, &wire, t0.elapsed().as_millis());
        Ok(wire)
    }
}

fn redact_pass_in_form(body: &str) -> String {
    if body.is_empty() {
        return String::new();
    }
    body.split('&')
        .map(|part| {
            if let Some((k, _)) = part.split_once('=') {
                if k.eq_ignore_ascii_case("PASS") {
                    return format!("{k}=REDACTED");
                }
            }
            part.to_string()
        })
        .collect::<Vec<_>>()
        .join("&")
}

fn page_state_tag(page: &PageState) -> String {
    match page {
        PageState::RedirectPdinput { .. } => "redirect_pdinput".into(),
        PageState::RedirectOther { .. } => "redirect_other".into(),
        PageState::Finished { .. } => "finished".into(),
        PageState::ServerError { .. } => "server_error".into(),
        PageState::WaitingEntry => "waiting_entry".into(),
        PageState::WaitingSelect => "waiting_select".into(),
        PageState::SelectDone => "select_done".into(),
        PageState::WaitingTurn => "waiting_turn".into(),
        PageState::Entry(f) => {
            if f.p1_waiting {
                "entry_occupied".into()
            } else {
                "entry_empty".into()
            }
        }
        PageState::PreviewCheck(_) => "preview_check".into(),
        PageState::PreviewSelect(_) => "preview_select".into(),
        PageState::BattleTurn(f) => format!("battle_{}", f.phase.action_name().to_ascii_lowercase()),
        PageState::Unknown => "unknown".into(),
    }
}

// ---------------------------------------------------------------------------
// Scenario Deck Library (validated against Gen 2 learnsets & PD0 codec)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ScenarioSpec {
    name: &'static str,
    p1_name: &'static str,
    p2_name: &'static str,
    lturn: u16,
    p1_txt: &'static str,
    p2_txt: &'static str,
}

const SCENARIOS: &[ScenarioSpec] = &[
    ScenarioSpec {
        name: "chaos-moves",
        p1_name: "fzChaos1",
        p2_name: "fzChaos2",
        lturn: 25,
        p1_txt: "\
Clefable @ Leftovers
Level: 50
- Metronome
- Encore
- Moonlight
- Rest

Gengar @ Miracle Berry
Level: 50
- Mean Look
- Perish Song
- Destiny Bond
- Thunderbolt

Alakazam @ Gold Berry
Level: 50
- Disable
- Recover
- Psychic
- Encore

Snorlax @ Mint Berry
Level: 55
- Double-Edge
- Curse
- Rest
- Sleep Talk

Zapdos @ Focus Band
Level: 50
- Thunderbolt
- Whirlwind
- Rest
- Sleep Talk

Misdreavus @ BrightPowder
Level: 50
- Pain Split
- Perish Song
- Mean Look
- Protect
",
        p2_txt: "\
Togetic @ Miracle Berry
Level: 50
- Metronome
- Mirror Move
- Encore
- Safeguard

Umbreon @ Leftovers
Level: 50
- Mean Look
- Baton Pass
- Charm
- Rest

Jolteon @ Gold Berry
Level: 50
- Baton Pass
- Substitute
- Thunderbolt
- Roar

Wobbuffet @ Focus Band
Level: 50
- Counter
- Mirror Coat
- Destiny Bond
- Safeguard

Skarmory @ Mint Berry
Level: 50
- Whirlwind
- Drill Peck
- Rest
- Curse

Hypno @ Quick Claw
Level: 50
- Disable
- Psych Up
- Psychic
- Rest
",
    },
    ScenarioSpec {
        name: "boom-and-band",
        p1_name: "fzBoom1",
        p2_name: "fzBoom2",
        lturn: 0,
        p1_txt: "\
Steelix @ Focus Band
Level: 50
- Explosion
- Earthquake
- Sandstorm
- Roar

Cloyster @ Quick Claw
Level: 50
- Spikes
- Explosion
- Ice Beam
- Surf

Exeggutor @ Gold Berry
Level: 50
- Leech Seed
- Explosion
- Sleep Powder
- Psychic

Forretress @ Leftovers
Level: 50
- Spikes
- Explosion
- Rapid Spin
- Toxic

Golem @ Soft Sand
Level: 50
- Explosion
- Earthquake
- Endure
- Rock Slide

Snorlax @ Mint Berry
Level: 55
- Self-Destruct
- Double-Edge
- Curse
- Rest
",
        p2_txt: "\
Gengar @ Focus Band
Level: 50
- Explosion
- Destiny Bond
- Curse
- Thunderbolt

Tyranitar @ Leftovers
Level: 55
- Rock Slide
- Crunch
- Earthquake
- Roar

Venusaur @ Miracle Berry
Level: 50
- Leech Seed
- Synthesis
- Razor Leaf
- Sleep Powder

Heracross @ Gold Berry
Level: 50
- Endure
- Reversal
- Megahorn
- Rest

Electrode @ Magnet
Level: 50
- Explosion
- Thunderbolt
- Thunder Wave
- Mirror Coat

Qwilfish @ Poison Barb
Level: 50
- Spikes
- Haze
- Sludge Bomb
- Hydro Pump
",
    },
    ScenarioSpec {
        name: "two-turn-and-lock",
        p1_name: "fzLock1",
        p2_name: "fzLock2",
        lturn: 25,
        p1_txt: "\
Dragonite @ Miracle Berry
Level: 55
- Outrage
- Fly
- Hyper Beam
- Protect

Marowak @ Thick Club
Level: 50
- Dig
- Thrash
- Earthquake
- Detect

Blastoise @ Mystic Water
Level: 50
- Skull Bash
- Rollout
- Bide
- Protect

Exeggutor @ Gold Berry
Level: 50
- Sunny Day
- SolarBeam
- Synthesis
- Protect

Tauros @ Pink Bow
Level: 50
- Hyper Beam
- Double-Edge
- Earthquake
- Rest

Snorlax @ Leftovers
Level: 50
- Rollout
- Hyper Beam
- Rest
- Sleep Talk
",
        p2_txt: "\
Zapdos @ Magnet
Level: 55
- Fly
- Detect
- Thunderbolt
- Rest

Charizard @ Charcoal
Level: 50
- Fly
- Dig
- Sunny Day
- Fire Blast

Miltank @ Leftovers
Level: 50
- Rollout
- Milk Drink
- Heal Bell
- Body Slam

Aerodactyl @ Focus Band
Level: 50
- Fly
- Hyper Beam
- Earthquake
- AncientPower

Nidoking @ Gold Berry
Level: 50
- Thrash
- Ice Beam
- Earthquake
- Thunderbolt

Moltres @ Miracle Berry
Level: 50
- Sky Attack
- Fly
- Sunny Day
- Fire Blast
",
    },
    ScenarioSpec {
        name: "transform-sketch-thief",
        p1_name: "fzXform1",
        p2_name: "fzXform2",
        lturn: 25,
        p1_txt: "\
Ditto @ Metal Powder
Level: 50
- Transform

Smeargle @ Focus Band
Level: 50
- Sketch

Porygon2 @ Miracle Berry
Level: 50
- Conversion
- Conversion 2
- Recover
- Tri Attack

Delibird @ Bitter Berry
Level: 50
- Present
- Thief
- Blizzard
- Rest

Pikachu @ Light Ball
Level: 50
- Thunderbolt
- Thunder Wave
- Encore
- Protect

Persian @ Berserk Gene
Level: 50
- Thief
- Swagger
- Body Slam
- Rest
",
        p2_txt: "\
Ditto @ Berry Juice
Level: 50
- Transform

Blissey @ Miracle Berry
Level: 50
- Present
- Soft-Boiled
- Heal Bell
- Flamethrower

Porygon2 @ Leftovers
Level: 50
- Conversion
- Conversion 2
- Ice Beam
- Recover

Smeargle @ Focus Band
Level: 50
- Sketch

Scizor @ Berry
Level: 50
- Thief
- Baton Pass
- Agility
- Steel Wing

Farfetch'd @ Stick
Level: 50
- Thief
- Slash
- Fly
- Swords Dance
",
    },
    ScenarioSpec {
        name: "status-and-nidoran",
        p1_name: "fzStat1",
        p2_name: "fzStat2",
        lturn: 25,
        p1_txt: "\
Nidoran-M (M) @ PRZCureBerry
Level: 50
- Toxic
- Double-Edge
- Blizzard
- Protect

Nidoran-F (F) @ PSNCureBerry
Level: 50
- Toxic
- Blizzard
- Bite
- Protect

Parasect @ Mint Berry
Level: 50
- Spore
- Stun Spore
- Giga Drain
- Protect

Miltank @ Leftovers
Level: 50
- Heal Bell
- Milk Drink
- Body Slam
- Growl

Starmie @ Burnt Berry
Level: 50
- Thunder Wave
- Ice Beam
- Recover
- Rapid Spin

Houndoom @ Ice Berry
Level: 50
- Fire Blast
- Crunch
- Pursuit
- Protect
",
        p2_txt: "\
Nidoran-F (F) @ Miracle Berry
Level: 50
- Toxic
- Thunder
- Blizzard
- Rest

Nidoran-M (M) @ Gold Berry
Level: 50
- Toxic
- Thunder
- Blizzard
- Rest

Blissey @ Leftovers
Level: 50
- Heal Bell
- Soft-Boiled
- Toxic
- Fire Blast

Gengar @ Mint Berry
Level: 50
- Hypnosis
- Nightmare
- Confuse Ray
- Thunderbolt

Jolteon @ PRZCureBerry
Level: 50
- Thunder Wave
- Thunderbolt
- Baton Pass
- Substitute

Suicune @ BrightPowder
Level: 55
- Surf
- Ice Beam
- Rest
- Sleep Talk
",
    },
    ScenarioSpec {
        name: "lturn-draw",
        p1_name: "fzDraw1",
        p2_name: "fzDraw2",
        lturn: 4,
        p1_txt: "\
Blissey @ Leftovers
Level: 50
- Soft-Boiled
- Protect
- Heal Bell
- Sing

Umbreon @ Gold Berry
Level: 50
- Protect
- Confuse Ray
- Charm
- Rest

Suicune @ Mint Berry
Level: 50
- Protect
- Rest
- Surf
- Roar

Skarmory @ Miracle Berry
Level: 50
- Protect
- Rest
- Whirlwind
- Toxic

Miltank @ Berry Juice
Level: 50
- Protect
- Milk Drink
- Heal Bell
- Growl

Snorlax @ Focus Band
Level: 55
- Protect
- Rest
- Curse
- Sleep Talk
",
        p2_txt: "\
Blissey @ Leftovers
Level: 50
- Soft-Boiled
- Protect
- Heal Bell
- Growl

Umbreon @ Gold Berry
Level: 50
- Protect
- Rest
- Charm
- Confuse Ray

Suicune @ Mint Berry
Level: 50
- Protect
- Rest
- Roar
- Surf

Skarmory @ Miracle Berry
Level: 50
- Protect
- Rest
- Whirlwind
- Curse

Miltank @ Berry Juice
Level: 50
- Protect
- Milk Drink
- Heal Bell
- Defense Curl

Snorlax @ Focus Band
Level: 55
- Protect
- Rest
- Curse
- Sleep Talk
",
    },
    ScenarioSpec {
        name: "names-edge",
        p1_name: "fzはの1",
        p2_name: "fzDRAW",
        lturn: 6,
        p1_txt: "\
Zapdos @ Leftovers
Level: 55
- Thunderbolt
- Hidden Power [Ice]
- Whirlwind
- Rest

Snorlax @ Mint Berry
Level: 50
- Double-Edge
- Earthquake
- Rest
- Sleep Talk

Starmie @ Miracle Berry
Level: 50
- Surf
- Psychic
- Recover
- Rapid Spin

Steelix @ Focus Band
Level: 50
- Earthquake
- Explosion
- Roar
- Curse

Gengar @ Gold Berry
Level: 50
- Thunderbolt
- Ice Punch
- Explosion
- Destiny Bond

Cloyster @ Quick Claw
Level: 50
- Spikes
- Surf
- Explosion
- Protect
",
        p2_txt: "\
Raikou @ Leftovers
Level: 55
- Thunderbolt
- Hidden Power [Water]
- Roar
- Rest

Snorlax @ Mint Berry
Level: 50
- Body Slam
- Belly Drum
- Rest
- Curse

Exeggutor @ Gold Berry
Level: 50
- Psychic
- Giga Drain
- Leech Seed
- Explosion

Marowak @ Thick Club
Level: 50
- Earthquake
- Rock Slide
- Swords Dance
- Hidden Power [Bug]

Misdreavus @ Miracle Berry
Level: 50
- Mean Look
- Perish Song
- Protect
- Pain Split

Miltank @ BrightPowder
Level: 50
- Body Slam
- Milk Drink
- Heal Bell
- Growl
",
    },
];

fn validate_all_scenarios(dex: &Dex, learnsets: &Learnsets) -> Result<usize, String> {
    let mut validated = 0usize;
    let mut errs = Vec::new();
    for sc in SCENARIOS {
        let ruleset = if sc.lturn == 0 {
            Ruleset::castle_free()
        } else {
            Ruleset::CastlePbs(nc2000_engine::rules::CastleOverlayConfig {
                turn_limit: Some(sc.lturn),
                ..nc2000_engine::rules::CastleOverlayConfig::free()
            })
        };
        for (side, txt) in [("p1", sc.p1_txt), ("p2", sc.p2_txt)] {
            match import_showdown_txt(txt, dex).and_then(|sets| {
                prepare_castle_team(&sets, dex, learnsets, ruleset).and_then(|(canon, pd0)| {
                    let recs: Vec<&str> = pd0
                        .strip_prefix("1_x_")
                        .ok_or_else(|| "bad PD0 prefix".to_string())?
                        .split("_x_")
                        .collect();
                    if recs.len() != 6 || !recs.iter().all(|r| r.split('_').count() == 26) {
                        return Err("malformed PD0 record layout".to_string());
                    }
                    first_legal_pick(&canon)?;
                    Ok(())
                })
            }) {
                Ok(()) => validated += 1,
                Err(e) => errs.push(format!("{} {side}: {e}", sc.name)),
            }
        }
    }
    if !errs.is_empty() {
        return Err(errs.join(" | "));
    }
    Ok(validated)
}

// ---------------------------------------------------------------------------
// 4-Way Cross-Check Oracle (BattleTurn HTML vs PDAT vs LLOG/Tracker vs Request)
// ---------------------------------------------------------------------------

#[derive(Default, Debug)]
struct CoverageStats {
    page_states: BTreeSet<String>,
    page_fingerprints: BTreeSet<String>,
    turn_phases: BTreeSet<String>,
    option_kinds: BTreeSet<String>,
    option_statuses: BTreeSet<String>,
    traps_seen: BTreeSet<String>,
}

impl CoverageStats {
    fn to_json(&self) -> Value {
        json!({
            "page_states": self.page_states,
            "page_fingerprints": self.page_fingerprints,
            "turn_phases": self.turn_phases,
            "option_kinds": self.option_kinds,
            "option_statuses": self.option_statuses,
            "traps_seen": self.traps_seen,
        })
    }
}

fn count_jsonl(path: &Path) -> Vec<Value> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .collect()
}

fn verify_recorded_side(
    dex: &Dex,
    room_url: &RoomUrl,
    trainer_name: &str,
    side_dir: &Path,
    records: &[RecordedExchange],
    random_driver: bool,
) -> Value {
    let castle_dir = side_dir.join("castle");
    let matches = count_jsonl(&castle_dir.join("matches.jsonl"));
    let anomalies: Vec<Value> = count_jsonl(&castle_dir.join("anomalies.jsonl"))
        .into_iter()
        .filter(|a| {
            !(random_driver
                && a["kind"].as_str() == Some("PREVIEW_FALLBACK")
                && a["detail"].as_str() == Some("random-driver"))
        })
        .collect();

    let mut decisions_rows = Vec::new();
    let dec_dir = castle_dir.join("decisions");
    if let Ok(rd) = fs::read_dir(&dec_dir) {
        let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            decisions_rows.extend(count_jsonl(&p));
        }
    }

    let mut fallbacks = Vec::new();
    let mut decision_unrecognized = 0usize;
    let mut battle_decisions = VecDeque::new();
    for row in &decisions_rows {
        if !row["fallback"].is_null()
            && !(random_driver && row["fallback"].as_str() == Some("random-driver"))
        {
            fallbacks.push(json!({
                "phase": row["phase"],
                "turn": row["turn"],
                "fallback": row["fallback"],
            }));
        }
        if let Some(arr) = row["unrecognized_llog_lines"].as_array() {
            decision_unrecognized += arr.len();
        }
        if row["phase"].as_str().is_some_and(|p| p != "preview") {
            battle_decisions.push_back(row.clone());
        }
    }

    let mut oracle_mismatches: Vec<String> = Vec::new();
    let mut cov = CoverageStats::default();
    let mut prev_cursor: Option<LlogCursor> = None;
    let mut turns_checked = 0usize;
    let room_ctx = RoomContext {
        room_url: room_url.clone(),
        trainer_name: trainer_name.to_string(),
        password: "REDACTED".to_string(),
    };

    // Walk recorded exchanges chronologically: pair each BattleTurn with companion PDAT/LLOG + POST + decision JSON.
    let mut i = 0usize;
    while i < records.len() {
        let rec = &records[i];
        cov.page_states.insert(rec.page_tag.clone());
        cov.page_fingerprints.insert(rec.page_fingerprint.clone());
        let req_url = RoomUrl::parse(&rec.url).unwrap_or_else(|_| room_url.clone());
        let wire = HttpWire {
            status_code: rec.status_code,
            location: rec.location.clone(),
            set_cookies: Vec::new(),
            html: rec.html.clone(),
            had_encoding_errors: false,
        };
        let page = decode_page(&wire, &req_url, Vocab::shared());

        if let PageState::BattleTurn(ref form) = page {
            cov.turn_phases
                .insert(form.phase.action_name().to_ascii_lowercase());
            for o in &form.options {
                cov.option_kinds.insert(format!("{:?}", o.kind));
                cov.option_statuses.insert(match &o.status {
                    OptionStatus::None => "none".into(),
                    OptionStatus::Explicit(s) => format!("explicit:{s}"),
                    OptionStatus::MaskedDot => "masked_dot".into(),
                });
            }

            // Look ahead for companion PDAT, LLOG, and POST MOVE before next non-companion page.
            let mut pdat_html: Option<&str> = None;
            let mut llog_html: Option<&str> = None;
            let mut posted_move: Option<String> = None;
            let mut j = i + 1;
            while j < records.len() {
                let nxt = &records[j];
                if nxt.method == "GET" && nxt.url.contains("ACTION=PDAT") {
                    pdat_html = Some(&nxt.html);
                    j += 1;
                    continue;
                }
                if nxt.method == "GET" && nxt.url.contains("ACTION=LLOG") {
                    llog_html = Some(&nxt.html);
                    j += 1;
                    continue;
                }
                if nxt.method == "POST" {
                    let pairs: BTreeMap<String, String> =
                        url::form_urlencoded::parse(nxt.req_body_redacted.as_bytes())
                            .map(|(k, v)| (k.into_owned(), v.into_owned()))
                            .collect();
                    if let Some(mv) = pairs.get("MOVE") {
                        posted_move = Some(mv.clone());
                    }
                }
                break;
            }

            if let Some(mv) = posted_move {
                turns_checked += 1;
                // 1. Verify committed POST option is legal on the recorded BattleTurn page.
                if let Err(e) = commit_action(
                    &page,
                    &ActionCommit::SubmitTurn {
                        option_value: mv.clone(),
                    },
                    &room_ctx,
                ) {
                    oracle_mismatches.push(format!(
                        "seq={} ({}): submitted MOVE={mv} rejected by commit_action: {e}",
                        rec.seq, rec.html_file
                    ));
                }

                // 2. Decode companion PDAT + LLOG and cross-check against TurnForm + ProtocolTracker + decision.request
                let pdat_opt = pdat_html
                    .filter(|h| !h.trim().is_empty())
                    .and_then(|h| decode_pdat(h, Vocab::shared()).ok())
                    .filter(|p| !p.mons.is_empty());

                let dec_row = battle_decisions.pop_front();
                let my_side = dec_row
                    .as_ref()
                    .and_then(|r| r["side"].as_u64())
                    .map(|s| s as usize);

                if let Some(lh) = llog_html {
                    let opts = LlogOptions {
                        emit_next_turn_on_tail: !form.phase.is_force_switch(),
                        known_max_hp: Default::default(),
                    };
                    match decode_llog(lh, None, &opts, Vocab::shared()) {
                        Ok(llog) => {
                            for trap in llog.traps_seen.keys() {
                                cov.traps_seen.insert(trap.clone());
                            }
                            if !llog.unknown_lines.is_empty() {
                                oracle_mismatches.push(format!(
                                    "seq={}: LLOG had unknown_lines: {:?}",
                                    rec.seq, llog.unknown_lines
                                ));
                            }
                            if let Some(ref cur) = prev_cursor {
                                if let Err(e) = castle_wire::sync_llog(cur, &llog, form) {
                                    oracle_mismatches.push(format!(
                                        "seq={}: incremental sync_llog failed: {e}",
                                        rec.seq
                                    ));
                                } else {
                                    prev_cursor = Some(LlogCursor::from_llog(&llog));
                                }
                            } else {
                                prev_cursor = Some(LlogCursor::from_llog(&llog));
                            }

                            // Replay LLOG into a fresh ProtocolTracker and cross-check against PDAT / TurnForm / Request.
                            if let Some(side) = my_side {
                                let mut tracker =
                                    ProtocolTracker::new_with_ruleset(side, Ruleset::castle_free());
                                for line in &llog.lines {
                                    tracker.push_line(dex, line);
                                }
                                let (tracker_mons, _) = tracker.snapshot(side);

                                // 4-way active & bench checks when PDAT is non-stale
                                if let Some(ref pd) = pdat_opt {
                                    // Check active HP agreement between TurnForm top table & PDAT
                                    if let (Some(sp), Some(f_hp), Some(f_max)) = (
                                        form.active_sides[side].species_id.as_deref(),
                                        form.active_sides[side].hp,
                                        form.active_sides[side].max_hp,
                                    ) {
                                        if let Some(pm) = pd
                                            .mons
                                            .iter()
                                            .find(|m| m.species_id.as_deref() == Some(sp))
                                        {
                                            if (pm.hp, pm.max_hp) != (f_hp, f_max) {
                                                oracle_mismatches.push(format!(
                                                    "seq={}: active {sp} HP mismatch form={f_hp}/{f_max} vs pdat={}/{}",
                                                    rec.seq, pm.hp, pm.max_hp
                                                ));
                                            }
                                            // Move PP check: W1..W4 option PP vs PDAT active moves
                                            for o in form
                                                .options
                                                .iter()
                                                .filter(|o| o.kind == OptionKind::Move)
                                            {
                                                if let (Some(mid), Some(o_pp)) =
                                                    (o.move_id.as_deref(), o.pp)
                                                {
                                                    if let Some(pmv) =
                                                        pm.moves.iter().find(|m| m.move_id == mid)
                                                    {
                                                        if pmv.pp != o_pp {
                                                            oracle_mismatches.push(format!(
                                                                "seq={}: active {sp} move {mid} PP mismatch form={o_pp} vs pdat={}",
                                                                rec.seq, pmv.pp
                                                            ));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // Check bench switch option HP & MaskedDot status agreement
                                    for o in form
                                        .options
                                        .iter()
                                        .filter(|o| o.kind == OptionKind::Switch)
                                    {
                                        if let Some(sp) = o.species_id.as_deref() {
                                            if let Some(pm) = pd
                                                .mons
                                                .iter()
                                                .find(|m| m.species_id.as_deref() == Some(sp))
                                            {
                                                if let (Some(o_hp), Some(o_max)) = (o.hp, o.max_hp) {
                                                    if (pm.hp, pm.max_hp) != (o_hp, o_max) {
                                                        oracle_mismatches.push(format!(
                                                            "seq={}: bench {sp} HP mismatch form={o_hp}/{o_max} vs pdat={}/{}",
                                                            rec.seq, pm.hp, pm.max_hp
                                                        ));
                                                    }
                                                }
                                                if o.status == OptionStatus::MaskedDot
                                                    && pm.status.is_empty()
                                                {
                                                    oracle_mismatches.push(format!(
                                                        "seq={}: bench {sp} shows MaskedDot `●` but PDAT status is empty",
                                                        rec.seq
                                                    ));
                                                }
                                                if let OptionStatus::Explicit(ref s) = o.status {
                                                    if !pm.status.is_empty() && pm.status != *s {
                                                        oracle_mismatches.push(format!(
                                                            "seq={}: bench {sp} explicit status `{s}` != PDAT `{}`",
                                                            rec.seq, pm.status
                                                        ));
                                                    }
                                                }
                                            }
                                            // Check MaskedDot against ProtocolTracker when PDAT absent or present
                                            if o.status == OptionStatus::MaskedDot {
                                                if let Some(slot) = llog.rosters[side]
                                                    .iter()
                                                    .position(|m| m.species_id == sp)
                                                {
                                                    if tracker.mon_status(side, slot)
                                                        == Status::None
                                                    {
                                                        oracle_mismatches.push(format!(
                                                            "seq={}: bench {sp} shows MaskedDot `●` but ProtocolTracker has Status::None",
                                                            rec.seq
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                // Check fainted consistency: on CHANGE, active must be fainted in request
                                if let Some(req_str) =
                                    dec_row.as_ref().and_then(|r| r["request"].as_str())
                                {
                                    if let Ok(req_val) = serde_json::from_str::<Value>(req_str) {
                                        if form.phase == TurnPhase::Change {
                                            let act_cond = req_val["side"]["pokemon"][0]
                                                ["condition"]
                                                .as_str()
                                                .unwrap_or("");
                                            if act_cond != "0 fnt" {
                                                oracle_mismatches.push(format!(
                                                    "seq={}: CHANGE request active condition `{act_cond}` != `0 fnt`",
                                                    rec.seq
                                                ));
                                            }
                                        }
                                        // Any tracker-fainted mon present in request MUST be `0 fnt`
                                        if let Some(arr) = req_val["side"]["pokemon"].as_array() {
                                            for pmon in arr {
                                                let ident = pmon["ident"].as_str().unwrap_or("");
                                                let sp_name =
                                                    ident.split(": ").nth(1).unwrap_or("");
                                                let cond = pmon["condition"].as_str().unwrap_or("");
                                                if let Some(slot) = llog.rosters[side]
                                                    .iter()
                                                    .position(|m| m.species == sp_name)
                                                {
                                                    if tracker_mons
                                                        .get(slot)
                                                        .is_some_and(|m| m.fainted)
                                                        && cond != "0 fnt"
                                                    {
                                                        oracle_mismatches.push(format!(
                                                            "seq={}: tracker-fainted {sp_name} had non-fnt request condition `{cond}`",
                                                            rec.seq
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            oracle_mismatches.push(format!("seq={}: decode_llog failed: {e}", rec.seq));
                        }
                    }
                }
            }
        }
        i += 1;
    }

    // Final saved LLOG check
    let mut final_llog_unknowns = 0usize;
    let mut final_llog_errs = Vec::new();
    let llog_dir = castle_dir.join("llog");
    if let Ok(rd) = fs::read_dir(&llog_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("html") {
                continue;
            }
            match fs::read_to_string(&p) {
                Ok(html) => match decode_preview(&html, Vocab::shared()) {
                    Ok(prev) => match decode_llog(
                        &html,
                        Some(&prev),
                        &LlogOptions::default(),
                        Vocab::shared(),
                    ) {
                        Ok(tr) => {
                            for t in tr.traps_seen.keys() {
                                cov.traps_seen.insert(t.clone());
                            }
                            final_llog_unknowns += tr.unknown_lines.len();
                        }
                        Err(e) => final_llog_errs.push(e.to_string()),
                    },
                    Err(e) => final_llog_errs.push(e.to_string()),
                },
                Err(e) => final_llog_errs.push(e.to_string()),
            }
        }
    }

    let outcomes: Vec<String> = matches
        .iter()
        .map(|m| m["outcome"].as_str().unwrap_or("?").to_string())
        .collect();

    let ok = matches.len() == 1
        && anomalies.is_empty()
        && fallbacks.is_empty()
        && decision_unrecognized == 0
        && final_llog_unknowns == 0
        && final_llog_errs.is_empty()
        && oracle_mismatches.is_empty();

    json!({
        "ok": ok,
        "exchanges": records.len(),
        "turns_checked": turns_checked,
        "matches": matches.len(),
        "outcomes": outcomes,
        "decisions": decisions_rows.len(),
        "anomalies": anomalies.len(),
        "fallbacks": fallbacks.len(),
        "decision_unrecognized": decision_unrecognized,
        "final_llog_unknowns": final_llog_unknowns,
        "final_llog_errs": final_llog_errs,
        "oracle_mismatches": oracle_mismatches,
        "coverage": cov.to_json(),
    })
}

// ---------------------------------------------------------------------------
// Offline Dry-Run Mode (zero network I/O, exercises RecordingTransport + 4-way oracle)
// ---------------------------------------------------------------------------

struct ScriptedReplayTransport {
    steps: VecDeque<HttpWire>,
}

impl CastleTransport for ScriptedReplayTransport {
    fn set_cookie(&mut self, _: &str, _: &str, _: &str) -> Result<(), String> {
        Ok(())
    }

    fn get(&mut self, url: &str) -> Result<HttpWire, String> {
        self.steps
            .pop_front()
            .ok_or_else(|| format!("dry-run transcript exhausted on GET {url}"))
    }

    fn post_raw(&mut self, url: &str, _: &str, _: u32) -> Result<HttpWire, String> {
        self.steps
            .pop_front()
            .ok_or_else(|| format!("dry-run transcript exhausted on POST {url}"))
    }
}

fn wire_html(html: &str) -> HttpWire {
    HttpWire {
        status_code: 200,
        location: String::new(),
        set_cookies: Vec::new(),
        html: html.to_string(),
        had_encoding_errors: false,
    }
}

fn run_dry_run(log_root: &Path, dex: &Dex, learnsets: &Learnsets) -> Result<Value, String> {
    let t0 = Instant::now();
    let validated_decks = validate_all_scenarios(dex, learnsets)?;
    let _ = fs::remove_dir_all(log_root);
    let side_dir = log_root.join("dry_run_p2");
    fs::create_dir_all(&side_dir).map_err(|e| e.to_string())?;

    let fixtures_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/castle_live_v1");
    let load_fix = |name: &str| -> Result<String, String> {
        fs::read_to_string(fixtures_dir.join(name))
            .map_err(|e| format!("read fixture {name}: {e}"))
    };

    let select_html = load_fix("06_preview_select.html")?;
    let turn0_html = load_fix("07_battle_turn0.html")?;
    let pdat_html = load_fix("08_pdat_live.html")?;
    let llog0_html = load_fix("09_llog_turn0_live.html")?;
    let win_html = load_fix("15_game_over_win.html")?;
    let final_llog = load_fix("14_llog_final_win.html")?;

    let team_path = side_dir.join("p2_team.txt");
    fs::write(
        &team_path,
        "Snorlax @ Leftovers\nLevel: 55\n- Double-Edge\n- Curse\n- Rest\n- Sleep Talk\n\n\
         Cloyster\nLevel: 50\n- Rest\n\n\
         Zapdos @ Mint Berry\nLevel: 50\n- Thunderbolt\n- Hidden Power Ice\n- Whirlwind\n- Rest\n\n\
         Starmie\nLevel: 50\n- Rest\n\n\
         Steelix @ Polkadot Bow\nLevel: 50\n- Earthquake\n- Toxic\n- Roar\n- Explosion\n\n\
         Gengar\nLevel: 50\n- Rest\n",
    )
    .map_err(|e| e.to_string())?;

    let room_str = "http://castle.invalid/PBS/_/N/PS.cgi";
    let room_url = RoomUrl::parse(room_str).map_err(|e| e.to_string())?;
    let replay = ScriptedReplayTransport {
        steps: VecDeque::from(vec![
            wire_html(&select_html),
            wire_html(&turn0_html),
            wire_html(&pdat_html),
            wire_html(&llog0_html),
            wire_html(&win_html),
            wire_html(&final_llog),
        ]),
    };
    let mut rec = RecordingTransport::new(replay, "dry_p2", room_url.clone(), side_dir.clone());
    let args = CastleArgs {
        room: room_str.to_string(),
        name: "nc2smoke2".to_string(),
        pass: "drypass".to_string(),
        mode: "host".to_string(),
        team: team_path.display().to_string(),
        iters: Some(16),
        preview_iters: Some(16),
        seed: Some(7),
        poll_ms: 500,
        games: 1,
        no_human_delay: true,
        probe_driver: true,
        log_dir: Some(side_dir.display().to_string()),
        quiet: true,
        ..CastleArgs::default()
    };

    run_with_transport(args, &mut rec, || false, |_, _, _| {})?;
    let report = verify_recorded_side(dex, &room_url, "nc2smoke2", &side_dir, &rec.records, false);
    let ok = report["ok"].as_bool() == Some(true)
        && report["turns_checked"].as_u64().unwrap_or(0) >= 1;

    Ok(json!({
        "ok": ok,
        "mode": "dry_run",
        "validated_scenario_decks": validated_decks,
        "scenarios": SCENARIOS.len(),
        "elapsed_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "log_dir": log_root.display().to_string(),
        "replay_oracle": report,
    }))
}

// ---------------------------------------------------------------------------
// Polite Live Mode (explicit --live opt-in only)
// ---------------------------------------------------------------------------

fn write_team_file(path: &Path, sets: &[PokemonSet]) -> Result<(), String> {
    let mut out = String::new();
    for s in sets {
        if s.item.is_empty() {
            out.push_str(&format!("{}\n", s.species));
        } else {
            out.push_str(&format!("{} @ {}\n", s.species, s.item));
        }
        out.push_str(&format!("Level: {}\n", s.level));
        for mv in &s.moves {
            out.push_str(&format!("- {mv}\n"));
        }
        out.push('\n');
    }
    fs::write(path, out).map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn run_live_game(
    dex: &Dex,
    game_dir: &Path,
    room: &str,
    sc_name: &str,
    p1_name: &str,
    p2_name: &str,
    lturn: u16,
    p1_team_path: &Path,
    p2_team_path: &Path,
    poll_ms: u64,
    timeout_sec: u64,
    iters: Option<u32>,
    preview_iters: Option<u32>,
    random_driver: bool,
    probe_driver: bool,
    seed: u64,
) -> Result<Value, String> {
    let room_url = RoomUrl::parse(room).map_err(|e| e.to_string())?;
    let p1_dir = game_dir.join("p1");
    let p2_dir = game_dir.join("p2");
    fs::create_dir_all(&p1_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&p2_dir).map_err(|e| e.to_string())?;

    let stop = Arc::new(AtomicBool::new(false));
    let gate = Arc::new((Mutex::new(None::<bool>), Condvar::new()));

    let stop_wd = Arc::clone(&stop);
    let gate_wd = Arc::clone(&gate);
    let wd = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(timeout_sec);
        while Instant::now() < deadline && !stop_wd.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(250));
        }
        if !stop_wd.swap(true, Ordering::Relaxed) {
            let (lock, cvar) = &*gate_wd;
            let mut g = lock.lock().unwrap();
            if g.is_none() {
                *g = Some(false);
                cvar.notify_all();
            }
        }
    });

    let p1_args = CastleArgs {
        room: room.to_string(),
        name: p1_name.to_string(),
        pass: "fzpass1".to_string(),
        msg: format!("fuzz:{sc_name}"),
        mode: "host".to_string(),
        team: p1_team_path.display().to_string(),
        iters,
        preview_iters,
        seed: Some(seed),
        poll_ms,
        host_timeout_sec: timeout_sec.min(90),
        games: 1,
        lturn,
        no_human_delay: true,
        random: random_driver,
        probe_driver,
        log_dir: Some(p1_dir.display().to_string()),
        quiet: true,
        ..CastleArgs::default()
    };
    let p2_args = CastleArgs {
        room: room.to_string(),
        name: p2_name.to_string(),
        pass: "fzpass2".to_string(),
        msg: format!("fuzz:{sc_name}"),
        mode: "join".to_string(),
        team: p2_team_path.display().to_string(),
        iters,
        preview_iters,
        seed: Some(seed.wrapping_add(1)),
        poll_ms,
        host_timeout_sec: timeout_sec.min(90),
        games: 1,
        lturn: 0, // Exercise P2 host L_TURN adoption
        no_human_delay: true,
        random: random_driver,
        probe_driver,
        log_dir: Some(p2_dir.display().to_string()),
        quiet: true,
        ..CastleArgs::default()
    };

    let stop_p1 = Arc::clone(&stop);
    let gate_p1 = Arc::clone(&gate);
    let p1_room_url = room_url.clone();
    let p1_dir_clone = p1_dir.clone();
    let h1 = thread::spawn(move || {
        let mut rec = RecordingTransport::new(
            PbsTcpTransport::new(),
            "p1",
            p1_room_url,
            p1_dir_clone,
        );
        let res = run_with_transport(
            p1_args,
            &mut rec,
            || stop_p1.load(Ordering::Relaxed),
            |status, _, _| {
                let (lock, cvar) = &*gate_p1;
                let mut g = lock.lock().unwrap();
                if g.is_none() {
                    *g = Some(status == "success");
                    cvar.notify_all();
                }
            },
        );
        let (lock, cvar) = &*gate_p1;
        let mut g = lock.lock().unwrap();
        if g.is_none() {
            *g = Some(false);
            cvar.notify_all();
        }
        (res, rec.records)
    });

    // Only launch P2 if P1 successfully hosted an empty room!
    let p1_entered = {
        let (lock, cvar) = &*gate;
        let mut g = lock.lock().unwrap();
        while g.is_none() {
            g = cvar.wait(g).unwrap();
        }
        g.unwrap_or(false)
    };

    let stop_p2 = Arc::clone(&stop);
    let p2_room_url = room_url.clone();
    let p2_dir_clone = p2_dir.clone();
    let h2 = thread::spawn(move || {
        if !p1_entered || stop_p2.load(Ordering::Relaxed) {
            return (Err("skipped_p2_room_not_entered".to_string()), Vec::new());
        }
        let mut rec = RecordingTransport::new(
            PbsTcpTransport::new(),
            "p2",
            p2_room_url,
            p2_dir_clone,
        );
        let res = run_with_transport(
            p2_args,
            &mut rec,
            || stop_p2.load(Ordering::Relaxed),
            |_, _, _| {},
        );
        (res, rec.records)
    });

    let (r1, rec1) = h1
        .join()
        .unwrap_or_else(|_| (Err("p1 panicked".into()), Vec::new()));
    let (r2, rec2) = h2
        .join()
        .unwrap_or_else(|_| (Err("p2 panicked".into()), Vec::new()));
    stop.store(true, Ordering::Relaxed);
    let _ = wd.join();

    let s1 = verify_recorded_side(dex, &room_url, p1_name, &p1_dir, &rec1, random_driver);
    let s2 = verify_recorded_side(dex, &room_url, p2_name, &p2_dir, &rec2, random_driver);
    let o1 = s1["outcomes"][0].as_str().unwrap_or("");
    let o2 = s2["outcomes"][0].as_str().unwrap_or("");
    let outcomes_consistent =
        matches!((o1, o2), ("WIN", "LOSE") | ("LOSE", "WIN") | ("DRAW", "DRAW"));
    let occupied = o1 == "OCCUPIED";

    let ok = !occupied
        && r1.is_ok()
        && r2.is_ok()
        && outcomes_consistent
        && s1["ok"].as_bool() == Some(true)
        && s2["ok"].as_bool() == Some(true);

    let report = json!({
        "ok": ok,
        "occupied": occupied,
        "scenario": sc_name,
        "lturn": lturn,
        "p1_err": r1.err(),
        "p2_err": r2.err(),
        "outcomes_consistent": outcomes_consistent,
        "p1": s1,
        "p2": s2,
    });
    let _ = fs::write(
        game_dir.join("oracle_report.json"),
        serde_json::to_string_pretty(&report).unwrap_or_default(),
    );
    Ok(report)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut live = false;
    let mut room = "N".to_string();
    let mut games: usize = 2;
    let mut scenario = "all".to_string();
    let mut seed: u64 = 1;
    let mut poll_ms: u64 = 1200;
    let mut cooldown_sec: u64 = 5;
    let mut timeout_sec: u64 = 180;
    let mut iters: Option<u32> = None;
    let mut preview_iters: Option<u32> = Some(64);
    let mut random_driver = false;
    let mut probe_driver = true;
    let mut p1_team_override: Option<PathBuf> = None;
    let mut p2_team_override: Option<PathBuf> = None;
    let mut log_root = PathBuf::from("/tmp/castle-live-fuzz");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--live" => {
                live = true;
                i += 1;
            }
            "--dry-run" => {
                live = false;
                i += 1;
            }
            "--room" if i + 1 < args.len() => {
                room = args[i + 1].clone();
                i += 2;
            }
            "--games" if i + 1 < args.len() => {
                games = args[i + 1].parse::<usize>().expect("valid --games").max(1);
                i += 2;
            }
            "--scenario" if i + 1 < args.len() => {
                scenario = args[i + 1].clone();
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("valid --seed");
                i += 2;
            }
            "--poll-ms" if i + 1 < args.len() => {
                poll_ms = args[i + 1].parse().expect("valid --poll-ms");
                i += 2;
            }
            "--cooldown-sec" if i + 1 < args.len() => {
                cooldown_sec = args[i + 1].parse().expect("valid --cooldown-sec");
                i += 2;
            }
            "--timeout-sec" if i + 1 < args.len() => {
                timeout_sec = args[i + 1].parse().expect("valid --timeout-sec");
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = Some(args[i + 1].parse().expect("valid --iters"));
                random_driver = false;
                probe_driver = false;
                i += 2;
            }
            "--raw-random" => {
                random_driver = true;
                probe_driver = false;
                i += 1;
            }
            "--probe-driver" => {
                random_driver = false;
                probe_driver = true;
                i += 1;
            }
            "--p1-team" if i + 1 < args.len() => {
                p1_team_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--p2-team" if i + 1 < args.len() => {
                p2_team_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--preview-iters" if i + 1 < args.len() => {
                preview_iters = Some(args[i + 1].parse().expect("valid --preview-iters"));
                i += 2;
            }
            "--log-dir" if i + 1 < args.len() => {
                log_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }

    let dex = load_dex();
    let learnsets = load_learnsets();

    if !live {
        match run_dry_run(&log_root, &dex, &learnsets) {
            Ok(summary) => {
                let ok = summary["ok"].as_bool() == Some(true);
                println!("{summary}");
                if !ok {
                    std::process::exit(1);
                }
            }
            Err(e) => {
                println!("{}", json!({"ok": false, "mode": "dry_run", "error": e}));
                std::process::exit(1);
            }
        }
        return;
    }

    // Polite live pacing guards
    let safe_poll_ms = poll_ms.max(MIN_LIVE_POLL_MS);
    let safe_cooldown_sec = cooldown_sec.max(MIN_LIVE_COOLDOWN_SEC);

    if let Err(e) = validate_all_scenarios(&dex, &learnsets) {
        println!("{}", json!({"ok": false, "mode": "live", "error": e}));
        std::process::exit(1);
    }

    let _ = fs::remove_dir_all(&log_root);
    let _ = fs::create_dir_all(&log_root);
    let t0 = Instant::now();
    let pool = embedded_v5_pool();
    let mut results = Vec::new();
    let mut failed_games = 0usize;
    let mut aborted_occupied = false;

    for g in 0..games {
        let game_dir = log_root.join(format!("game_{:03}", g + 1));
        let _ = fs::create_dir_all(&game_dir);
        let p1_team_path = game_dir.join("p1_team.txt");
        let p2_team_path = game_dir.join("p2_team.txt");

        let (sc_name, p1_name, p2_name, lturn) =
            if let (Some(t1), Some(t2)) = (&p1_team_override, &p2_team_override) {
                fs::copy(t1, &p1_team_path).expect("copy --p1-team");
                fs::copy(t2, &p2_team_path).expect("copy --p2-team");
                ("custom-pair", "fzCov1", "fzCov2", 25u16)
            } else if scenario == "meta-pool" {
            let i1 = (seed as usize + g * 2) % pool.teams.len();
            let i2 = (seed as usize + g * 2 + 1) % pool.teams.len();
            write_team_file(&p1_team_path, &pool.teams[i1].sets).unwrap();
            write_team_file(&p2_team_path, &pool.teams[i2].sets).unwrap();
            ("meta-pool", "fzMeta1", "fzMeta2", 0u16)
        } else {
            let sc = if scenario == "all" {
                &SCENARIOS[(seed as usize + g) % SCENARIOS.len()]
            } else {
                SCENARIOS
                    .iter()
                    .find(|s| s.name == scenario)
                    .unwrap_or_else(|| {
                        eprintln!("unknown --scenario `{scenario}`");
                        std::process::exit(2);
                    })
            };
            fs::write(&p1_team_path, sc.p1_txt).unwrap();
            fs::write(&p2_team_path, sc.p2_txt).unwrap();
            (sc.name, sc.p1_name, sc.p2_name, sc.lturn)
        };

        let report = match run_live_game(
            &dex,
            &game_dir,
            &room,
            sc_name,
            p1_name,
            p2_name,
            lturn,
            &p1_team_path,
            &p2_team_path,
            safe_poll_ms,
            timeout_sec,
            iters,
            preview_iters,
            random_driver,
            probe_driver,
            seed.wrapping_add(g as u64 * 100),
        ) {
            Ok(r) => r,
            Err(e) => json!({"ok": false, "scenario": sc_name, "error": e}),
        };

        if report["occupied"].as_bool() == Some(true) {
            aborted_occupied = true;
            results.push(report);
            break;
        }
        if report["ok"].as_bool() != Some(true) {
            failed_games += 1;
        }
        results.push(report);

        if g + 1 < games {
            thread::sleep(Duration::from_secs(safe_cooldown_sec));
        }
    }

    let ok = !aborted_occupied && failed_games == 0 && !results.is_empty();
    let summary = json!({
        "ok": ok,
        "mode": "live",
        "room": room,
        "games_run": results.len(),
        "failed_games": failed_games,
        "aborted_occupied": aborted_occupied,
        "poll_ms": safe_poll_ms,
        "cooldown_sec": safe_cooldown_sec,
        "elapsed_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        "log_dir": log_root.display().to_string(),
        "games": results,
    });
    println!("{summary}");
    if !ok {
        std::process::exit(1);
    }
}
