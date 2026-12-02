//! Native Pokemon Showdown WebSocket bot (`nc2000-bot ps`).
//! Supports blind (adaptive default), static & dynamic open mode
//! (`NC2000_DYNAMIC_OPEN_TOKEN` -> `|/nc2000botauth` + `|nc2000openteam|`),
//! `--team-dir` (zero `PS_ROOT` dependency), reconnect/resume, and
//! write-time pseudonymized decision + match JSONL logging.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nc2000_bot::preview::MetaPool;
use nc2000_bot::{BeliefPrior, PickPrior, ProtocolAgent, RmConfig, SplitMix64};
use nc2000_engine::battle::PokemonSet;
use nc2000_engine::dex::{toid, Dex};
use nc2000_engine::rules::Ruleset;
use nc2000_engine::state::{Battle, Pokemon, RequestKind, Status, BOOST_NAMES};
use nc2000_engine::validate::Learnsets;
use serde_json::{json, Value};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{connect, Message, WebSocket};

use crate::assets::{
    live_search, load_dex, load_learnsets, os_entropy_u64, provenance, search_profiles,
    utc_now_file_stamp, utc_now_iso, EMBEDDED_BELIEF_POOL_V3_JSON,
};
use crate::config::{PsAccountConfig, DEFAULT_PS_FORMAT};
use crate::logger::{append_jsonl, safe_eprintln, safe_println};
use crate::runtime::{ConnectedGuard, MatchGuard, ServiceControl};
use crate::teams::{
    canonicalize_sets, embedded_v5_pool, load_pool_file, load_team_dir, pack_team, pick_team,
    unpack_team, ChosenTeam, TeamPool,
};

const DYNAMIC_OPEN_FORMAT_ID: &str = "gen2nintendocup2000noohkostadium2strict";
const DEBOUNCE_MS: u64 = 100;
const MAX_DEBOUNCE_CAP_MS: u64 = 500;
const RECONNECT_MS: u64 = 500;
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(10);
const WS_PING_IDLE: Duration = Duration::from_secs(30);
const WS_PONG_TIMEOUT: Duration = Duration::from_secs(15);
const LOGIN_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const LOGIN_OVERALL_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Debug, Clone)]
pub struct PsArgs {
    /// PS server URL (`ws://...`, `wss://...`, or `host:port`)
    pub server: String,
    /// Login username
    pub name: String,
    /// Optional password for registered account
    pub password: String,
    /// PS login server base URL
    pub loginserver: String,
    /// Format ID
    pub format: String,
    /// Team spec: pool:random | pool:ID | pool:IDX | FILE.json
    pub team: String,
    /// Custom own-team pool JSON override
    pub pool: Option<String>,
    /// Directory of Showdown .txt teams (reloaded before each battle)
    pub team_dir: Option<String>,
    /// Skip validator when loading --team-dir
    pub no_validate_pool: bool,
    /// Challenge this user repeatedly until --games complete
    pub challenge: String,
    /// Accept incoming challenges: 'any' or comma-separated usernames
    pub accept: String,
    /// Number of complete battles to play (0 = unlimited)
    pub games: u64,
    /// Information mode: blind | open
    pub mode: String,
    /// Static opponent team JSON for --mode open
    pub opp_team_file: Option<String>,
    /// Dynamic-open shared secret (env: NC2000_DYNAMIC_OPEN_TOKEN)
    pub dynamic_open_token: String,
    /// Fixed battle search iterations (disables adaptive default)
    pub iters: Option<u32>,
    /// Override live team preview iterations
    pub preview_iters: Option<u32>,
    /// Base RNG seed
    pub seed: Option<u64>,
    /// Uniform legal random driver (no search)
    pub random: bool,
    /// Turn battle timer on in every battle
    pub timer: bool,
    /// Lobby room to join after login
    pub lobby: String,
    /// Do not join a lobby room
    pub no_lobby: bool,
    /// Optional community belief prior JSON path
    pub belief_prior: Option<String>,
    /// Optional team preview pick prior JSON path
    pub pick_prior: Option<String>,
    /// Directory for plaintext decision and match JSONL logs
    pub log_dir: Option<String>,
    /// Minimal console logging
    pub quiet: bool,
}

impl Default for PsArgs {
    fn default() -> Self {
        Self {
            server: String::new(),
            name: String::new(),
            password: String::new(),
            loginserver: "https://play.pokemonshowdown.com".to_string(),
            format: DEFAULT_PS_FORMAT.to_string(),
            team: "pool:random".to_string(),
            pool: None,
            team_dir: None,
            no_validate_pool: false,
            challenge: String::new(),
            accept: String::new(),
            games: 1,
            mode: "blind".to_string(),
            opp_team_file: None,
            dynamic_open_token: String::new(),
            iters: None,
            preview_iters: None,
            seed: None,
            random: false,
            timer: false,
            lobby: "lobby".to_string(),
            no_lobby: false,
            belief_prior: None,
            pick_prior: None,
            log_dir: None,
            quiet: false,
        }
    }
}

fn is_noise_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "" | "init"
            | "title"
            | "j"
            | "J"
            | "l"
            | "L"
            | "n"
            | "N"
            | "join"
            | "leave"
            | "name"
            | "c"
            | "c:"
            | "chat"
            | ":"
            | "raw"
            | "html"
            | "uhtml"
            | "uhtmlchange"
            | "inactive"
            | "inactiveoff"
            | "bigerror"
            | "debug"
            | "seed"
            | "askreg"
            | "deinit"
            | "expire"
            | "pm"
            | "usercount"
            | "formats"
            | "updatesearch"
            | "updatechallenges"
            | "updateuser"
            | "queryresponse"
            | "popup"
            | "nametaken"
            | "challstr"
            | "rated"
            | "notify"
            | "tempnotify"
            | "tempnotifyoff"
            | "hidelines"
            | "unlink"
            | "b"
            | "battle"
            | "nc2000openteam"
            | "nc2000botauth"
    )
}

fn normalize_ws_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    let mut u = if lower.starts_with("ws://") {
        format!("ws://{}", &trimmed[5..])
    } else if lower.starts_with("wss://") {
        format!("wss://{}", &trimmed[6..])
    } else {
        format!("ws://{trimmed}")
    };
    if !u.ends_with("/showdown/websocket") {
        u = format!("{u}/showdown/websocket");
    }
    u
}

fn set_ws_timeouts(
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
    read_timeout: Duration,
    write_timeout: Duration,
) {
    match ws.get_mut() {
        MaybeTlsStream::Plain(stream) => {
            let _ = stream.set_read_timeout(Some(read_timeout));
            let _ = stream.set_write_timeout(Some(write_timeout));
        }
        MaybeTlsStream::Rustls(stream) => {
            let _ = stream.get_mut().set_read_timeout(Some(read_timeout));
            let _ = stream.get_mut().set_write_timeout(Some(write_timeout));
        }
        _ => {}
    }
}

fn send_ws_text(ws: &mut WebSocket<MaybeTlsStream<TcpStream>>, msg: &str) -> Result<(), String> {
    ws.send(Message::Text(msg.to_string()))
        .map_err(|e| format!("websocket send error: {e}"))
}

enum BattleErr {
    WsSend(String),
    Room(String),
}

enum LoginErr {
    Transient(String),
    Fatal(String),
}

fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

fn count_faints(req: &Value) -> usize {
    req.get("side")
        .and_then(|s| s.get("pokemon"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter(|p| {
                    p.get("condition")
                        .and_then(Value::as_str)
                        .map(|c| c.ends_with(" fnt"))
                        .unwrap_or(false)
                })
                .count()
        })
        .unwrap_or(0)
}

fn parse_level_from_details(details: &str) -> u32 {
    for part in details.split(',') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix('L') {
            if let Ok(lv) = rest.parse::<u32>() {
                return lv;
            }
        }
    }
    100
}

fn random_choice(req: &Value, rng: &mut SplitMix64) -> String {
    if req.get("teamPreview").and_then(Value::as_bool).unwrap_or(false) {
        let mons = req
            .get("side")
            .and_then(|s| s.get("pokemon"))
            .and_then(Value::as_array);
        if let Some(mons) = mons {
            let size = req
                .get("maxChosenTeamSize")
                .and_then(Value::as_u64)
                .unwrap_or(3) as usize;
            let levels: Vec<u32> = mons
                .iter()
                .map(|p| {
                    parse_level_from_details(
                        p.get("details").and_then(Value::as_str).unwrap_or(""),
                    )
                })
                .collect();
            for _ in 0..200 {
                let mut order: Vec<usize> = (1..=mons.len()).collect();
                for i in (1..order.len()).rev() {
                    let j = rng.below(i + 1);
                    order.swap(i, j);
                }
                let pick = &order[..size.min(order.len())];
                let sum: u32 = pick.iter().map(|&s| levels[s - 1]).sum();
                if sum <= 155 {
                    let digits: String = pick.iter().map(|s| s.to_string()).collect();
                    return format!("team {digits}");
                }
            }
            let mut order: Vec<usize> = (1..=mons.len()).collect();
            order.sort_by_key(|&s| levels[s - 1]);
            let digits: String = order[..size.min(order.len())]
                .iter()
                .map(|s| s.to_string())
                .collect();
            return format!("team {digits}");
        }
    }
    if req.get("forceSwitch").is_some() {
        if let Some(mons) = req
            .get("side")
            .and_then(|s| s.get("pokemon"))
            .and_then(Value::as_array)
        {
            let can: Vec<usize> = mons
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    !p.get("active").and_then(Value::as_bool).unwrap_or(false)
                        && !p
                            .get("condition")
                            .and_then(Value::as_str)
                            .map(|c| c.ends_with(" fnt"))
                            .unwrap_or(false)
                })
                .map(|(i, _)| i + 1)
                .collect();
            if !can.is_empty() {
                return format!("switch {}", can[rng.below(can.len())]);
            }
        }
        return "default".to_string();
    }
    if let Some(moves) = req
        .get("active")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(|a| a.get("moves"))
        .and_then(Value::as_array)
    {
        let can: Vec<usize> = moves
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                !match m.get("disabled") {
                    Some(Value::Bool(b)) => *b,
                    Some(Value::String(s)) => !s.is_empty(),
                    _ => false,
                }
            })
            .map(|(i, _)| i + 1)
            .collect();
        if !can.is_empty() {
            return format!("move {}", can[rng.below(can.len())]);
        }
        return "move 1".to_string();
    }
    "default".to_string()
}

fn state_view_json(dex: &Dex, b: &Battle) -> Value {
    let status_str = |s: Status| match s {
        Status::None => "",
        other => other.as_str(),
    };
    let req_str = |r: Option<RequestKind>| match r {
        Some(RequestKind::TeamPreview) => "teampreview",
        Some(RequestKind::Move) => "move",
        Some(RequestKind::Switch) => "switch",
        Some(RequestKind::Wait) | None => "",
    };
    let poke_val = |p: &Pokemon| {
        let mut boosts = serde_json::Map::new();
        for (&v, &name) in p.boosts.iter().zip(BOOST_NAMES.iter()) {
            boosts.insert(name.to_string(), json!(v));
        }
        let moves: Vec<Value> = p
            .move_slots
            .iter()
            .map(|s| {
                json!({
                    "id": dex.moves.key(s.id),
                    "pp": s.pp,
                    "maxpp": s.maxpp,
                    "disabled": s.disabled,
                })
            })
            .collect();
        let vols: Vec<&str> = p.volatiles.iter().map(|(id, _)| dex.conds_key(*id)).collect();
        json!({
            "species": dex.species.get(p.species).name,
            "level": p.level,
            "hp": p.hp,
            "maxhp": p.maxhp,
            "fainted": p.fainted,
            "status": status_str(p.status),
            "item": p.item.map(|i| dex.items.key(i)).unwrap_or(""),
            "boosts": boosts,
            "moves": moves,
            "volatiles": vols,
        })
    };
    let sides: Vec<Value> = b
        .sides
        .iter()
        .map(|s| {
            let conds: Vec<&str> = s
                .side_conditions
                .iter()
                .map(|(id, _)| dex.conds_key(*id))
                .collect();
            let pokemon: Vec<Value> = s
                .party
                .iter()
                .filter_map(|&slot| s.roster.get(slot as usize))
                .map(poke_val)
                .collect();
            json!({
                "request": req_str(s.request),
                "sideConditions": conds,
                "pokemon": pokemon,
            })
        })
        .collect();
    json!({
        "turn": b.turn,
        "ended": b.ended,
        "weather": b.field.weather.map(|w| dex.conds_key(w)).unwrap_or(""),
        "sides": sides,
    })
}

struct BattleDriver {
    room: String,
    match_id: String,
    battle_idx: u64,
    own_team: ChosenTeam,
    agent: Option<ProtocolAgent>,
    side: Option<usize>,
    foe_name: Option<String>,
    dynamic_opp_sets: Option<Vec<PokemonSet>>,
    opp_pinned: bool,
    line_buffer: Vec<String>,
    visible_lines: Vec<String>,
    logged_line_count: usize,
    agent_seed: u64,
    protocol_reset: bool,
    logged_rqids: HashSet<String>,
    pending_req: Option<String>,
    req_received_at: Option<Instant>,
    last_req: Option<String>,
    err_recoveries: u32,
    sentchoice: Option<String>,
    saw_preview_line: bool,
    last_move_act_turn: u16,
    allow_same_turn_move: bool,
    faints_seen: [usize; 2],
    side_active_fainted: [bool; 2],
    side_pending_bp: [bool; 2],
    act_deadline: Option<Instant>,
    retries: u32,
    ended: bool,
    ended_at: Option<Instant>,
    turn: u16,
    decisions: u32,
    result: Option<String>,
    timer_sent: bool,
    initialized: bool,
    awaiting_replay: bool,
}

impl BattleDriver {
    fn new(account_name: &str, room: String, battle_idx: u64, own_team: ChosenTeam) -> Self {
        static GLOBAL_MATCH_SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = GLOBAL_MATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let acct_id = toid(account_name);
        let acct_part = if acct_id.is_empty() { "ps" } else { &acct_id };
        let match_id = format!(
            "{}-{acct_part}-g{}-s{seq}",
            utc_now_file_stamp(),
            battle_idx + 1
        );
        Self {
            room,
            match_id,
            battle_idx,
            own_team,
            agent: None,
            side: None,
            foe_name: None,
            dynamic_opp_sets: None,
            opp_pinned: false,
            line_buffer: Vec::new(),
            visible_lines: Vec::new(),
            logged_line_count: 0,
            agent_seed: 0,
            protocol_reset: false,
            logged_rqids: HashSet::new(),
            pending_req: None,
            req_received_at: None,
            last_req: None,
            err_recoveries: 0,
            sentchoice: None,
            saw_preview_line: false,
            last_move_act_turn: 0,
            allow_same_turn_move: false,
            faints_seen: [0, 0],
            side_active_fainted: [false, false],
            side_pending_bp: [false, false],
            act_deadline: None,
            retries: 0,
            ended: false,
            ended_at: None,
            turn: 0,
            decisions: 0,
            result: None,
            timer_sent: false,
            initialized: false,
            awaiting_replay: false,
        }
    }

    fn reset_for_rejoin(&mut self) {
        self.agent = None;
        self.opp_pinned = false;
        self.line_buffer.clear();
        self.visible_lines.clear();
        self.logged_line_count = 0;
        self.protocol_reset = true;
        self.pending_req = None;
        self.req_received_at = None;
        self.last_req = None;
        self.err_recoveries = 0;
        self.sentchoice = None;
        self.saw_preview_line = false;
        self.turn = 0;
        self.last_move_act_turn = 0;
        self.allow_same_turn_move = false;
        self.faints_seen = [0, 0];
        self.side_active_fainted = [false, false];
        self.side_pending_bp = [false, false];
        self.retries = 0;
        self.act_deadline = None;
        self.awaiting_replay = false;
    }

    fn request_wait_reason(&self, req: &Value) -> Option<String> {
        if self.awaiting_replay {
            return Some("rejoin room replay pending".to_string());
        }
        if req.get("wait").and_then(Value::as_bool).unwrap_or(false) {
            return None;
        }
        if req
            .get("teamPreview")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return if self.saw_preview_line {
                None
            } else {
                Some("teampreview request before |teampreview| line".to_string())
            };
        }
        let side_idx = if req
            .get("side")
            .and_then(|s| s.get("id"))
            .and_then(Value::as_str)
            == Some("p2")
        {
            1
        } else {
            0
        };
        let req_faints = count_faints(req);
        if req_faints > self.faints_seen[side_idx] {
            return Some(format!(
                "request faints ({req_faints}) ahead of |faint| lines ({})",
                self.faints_seen[side_idx]
            ));
        }
        if req.get("forceSwitch").is_some() {
            if !self.side_active_fainted[side_idx] && !self.side_pending_bp[side_idx] {
                return Some("forceSwitch request before |faint| or Baton Pass |move|".to_string());
            }
            return None;
        }
        if self.turn < 1 {
            return Some("move request before |turn| 1".to_string());
        }
        if self.turn == self.last_move_act_turn && !self.allow_same_turn_move {
            return Some(format!("move request before |turn| > {}", self.last_move_act_turn));
        }
        None
    }
}

struct RuntimeCtx {
    args: PsArgs,
    dex: Dex,
    learnsets: Learnsets,
    meta_pool: MetaPool,
    belief_prior: Option<Arc<BeliefPrior>>,
    pick_prior: Option<Arc<PickPrior>>,
    rng: SplitMix64,
    dynamic_open: bool,
    static_opp_sets: Option<Vec<PokemonSet>>,
    adaptive_battle: bool,
    battle_iters: u32,
    preview_iters: u32,
    search_c: f64,
    seed_pinned: bool,
    base_seed: u64,
    games_done: u64,
    wins: u64,
    losses: u64,
    ties: u64,
    total_turns: u64,
    total_decisions: u64,
    rejections: u64,
    desyncs: u64,
}

impl RuntimeCtx {
    fn log(&self, msg: &str) {
        if !self.args.quiet {
            safe_eprintln(&format!("[ps:{}] {msg}", self.args.name));
        }
    }

    fn load_own_pool(&self) -> Result<(TeamPool, String), String> {
        if let Some(dir) = &self.args.team_dir {
            let pool = load_team_dir(
                Path::new(dir),
                &self.dex,
                &self.learnsets,
                Ruleset::PsStadium2,
                !self.args.no_validate_pool,
            )?;
            return Ok((pool, format!("team-dir:{dir}")));
        }
        if let Some(file) = &self.args.pool {
            let pool = load_pool_file(Path::new(file))?;
            return Ok((pool, format!("pool:{file}")));
        }
        Ok((embedded_v5_pool(), "v5".to_string()))
    }

    fn pick_next_team(&mut self) -> Result<ChosenTeam, String> {
        let (pool, label) = self.load_own_pool()?;
        pick_team(
            &self.args.team,
            &pool,
            &label,
            &self.dex,
            &self.learnsets,
            Ruleset::PsStadium2,
            &mut self.rng,
        )
    }

    fn log_decision_path(&self, match_id: &str) -> Option<PathBuf> {
        self.args
            .log_dir
            .as_ref()
            .map(|d| Path::new(d).join("ps").join("decisions").join(format!("{match_id}.jsonl")))
    }

    fn log_matches_path(&self) -> Option<PathBuf> {
        self.args
            .log_dir
            .as_ref()
            .map(|d| Path::new(d).join("ps").join("matches.jsonl"))
    }
}

/// Long-running self-healing PS service loop for consumer mode.
/// Wraps `run_with_control` so transient errors (e.g., temporary missing `team_dir`
/// or login server outage) retry cleanly with backoff without affecting other services.
pub fn run_service(acct: PsAccountConfig, log_dir: PathBuf, control: ServiceControl) {
    let args = PsArgs {
        server: acct.server,
        name: acct.name.clone(),
        password: acct.password,
        loginserver: "https://play.pokemonshowdown.com".to_string(),
        format: DEFAULT_PS_FORMAT.to_string(),
        team: "pool:random".to_string(),
        pool: None,
        team_dir: acct.team_dir.map(|p| p.to_string_lossy().into_owned()),
        no_validate_pool: true,
        challenge: String::new(),
        accept: acct.accept,
        games: 0,
        mode: acct.mode,
        opp_team_file: None,
        dynamic_open_token: acct.dynamic_open_token,
        iters: None,
        preview_iters: None,
        seed: None,
        random: false,
        timer: false,
        lobby: acct.lobby,
        no_lobby: false,
        belief_prior: None,
        pick_prior: None,
        log_dir: Some(log_dir.to_string_lossy().into_owned()),
        quiet: false,
    };

    let mut backoff_secs: u64 = 2;
    while !control.is_shutdown() {
        let started = Instant::now();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_with_control(args.clone(), Some(control.clone()))
        }));
        match res {
            Ok(Ok(())) => {
                if control.is_shutdown() {
                    break;
                }
                backoff_secs = 2;
            }
            Ok(Err(err)) => {
                safe_eprintln(&format!(
                    "[ps:{}] service error: {err}; retrying in {backoff_secs}s",
                    acct.name
                ));
                if started.elapsed() >= Duration::from_secs(60) {
                    backoff_secs = 2;
                }
                if !control.sleep_interruptible(Duration::from_secs(backoff_secs)) {
                    break;
                }
                backoff_secs = (backoff_secs * 2).min(30);
            }
            Err(_) => {
                safe_eprintln(&format!(
                    "[ps:{}] service panicked (isolated); restarting in {backoff_secs}s",
                    acct.name
                ));
                control.mark_unhealthy();
                if !control.sleep_interruptible(Duration::from_secs(backoff_secs)) {
                    break;
                }
                backoff_secs = (backoff_secs * 2).min(30);
            }
        }
    }
    safe_eprintln(&format!("[ps:{}] service stopped", acct.name));
}

pub fn run_with_control(args: PsArgs, control: Option<ServiceControl>) -> Result<(), String> {
    if !matches!(args.mode.as_str(), "blind" | "open") {
        return Err("--mode must be `blind` or `open`".to_string());
    }
    let dex = load_dex();
    let learnsets = load_learnsets();
    let meta_pool: MetaPool = serde_json::from_str(EMBEDDED_BELIEF_POOL_V3_JSON)
        .map_err(|e| format!("parse embedded belief pool: {e}"))?;

    let profiles = search_profiles();
    let live = live_search();
    let is_open = args.mode == "open";
    let search_c = if is_open {
        profiles.open.c
    } else {
        profiles.blind.c
    };
    let adaptive_battle = !is_open && args.iters.is_none() && !args.random;
    let battle_iters = if let Some(n) = args.iters {
        n
    } else if is_open {
        profiles.open.iterations
    } else {
        live.adaptive_cap()
    };
    let preview_iters = if let Some(n) = args.preview_iters {
        n
    } else if let Some(n) = args.iters {
        n.saturating_mul(5)
    } else if is_open {
        profiles.open.iterations.saturating_mul(5)
    } else {
        live.unknown_preview
    };

    let mut dynamic_open = false;
    let mut static_opp_sets = None;
    if is_open {
        if let Some(f) = &args.opp_team_file {
            let raw = fs::read_to_string(f).map_err(|e| format!("read --opp-team-file {f}: {e}"))?;
            let val: Value =
                serde_json::from_str(&raw).map_err(|e| format!("parse --opp-team-file: {e}"))?;
            let arr = if val.is_array() {
                val
            } else if let Some(s) = val.get("sets") {
                s.clone()
            } else {
                return Err("--opp-team-file must be JSON array or {sets:[...]}".to_string());
            };
            let sets: Vec<PokemonSet> =
                serde_json::from_value(arr).map_err(|e| format!("decode opp sets: {e}"))?;
            if sets.is_empty() {
                return Err("--opp-team-file contains no sets".to_string());
            }
            static_opp_sets = Some(canonicalize_sets(&sets, &dex, &learnsets, Ruleset::PsStadium2)?);
        } else {
            dynamic_open = true;
            if toid(&args.format) != DYNAMIC_OPEN_FORMAT_ID {
                return Err(format!(
                    "dynamic --mode open is only supported for {DYNAMIC_OPEN_FORMAT_ID}"
                ));
            }
            if args.challenge.is_empty() && args.accept.is_empty() {
                return Err("dynamic --mode open requires --challenge or --accept".to_string());
            }
            if args.dynamic_open_token.trim().len() < 32 {
                return Err(
                    "dynamic --mode open requires NC2000_DYNAMIC_OPEN_TOKEN (>= 32 chars)"
                        .to_string(),
                );
            }
        }
    }

    let belief_prior = if let Some(p) = &args.belief_prior {
        let text = fs::read_to_string(p).map_err(|e| format!("read --belief-prior {p}: {e}"))?;
        let parsed = BeliefPrior::from_json(&text);
        if parsed.is_empty() {
            None
        } else {
            Some(Arc::new(parsed))
        }
    } else {
        None
    };

    let pick_prior = if let Some(p) = &args.pick_prior {
        let text = fs::read_to_string(p).map_err(|e| format!("read --pick-prior {p}: {e}"))?;
        match PickPrior::from_json(&text) {
            Ok(parsed) => Some(Arc::new(parsed)),
            Err(e) => {
                eprintln!("[ps:{}] warning: invalid --pick-prior ({e}); ignoring", args.name);
                None
            }
        }
    } else {
        None
    };

    let seed_pinned = args.seed.is_some();
    let base_seed = args.seed.unwrap_or_else(os_entropy_u64);
    let mut ctx = RuntimeCtx {
        args,
        dex,
        learnsets,
        meta_pool,
        belief_prior,
        pick_prior,
        rng: SplitMix64::new(base_seed),
        dynamic_open,
        static_opp_sets,
        adaptive_battle,
        battle_iters,
        preview_iters,
        search_c,
        seed_pinned,
        base_seed,
        games_done: 0,
        wins: 0,
        losses: 0,
        ties: 0,
        total_turns: 0,
        total_decisions: 0,
        rejections: 0,
        desyncs: 0,
    };

    // Validate team source upfront so config typos fail immediately.
    let initial_team = ctx.pick_next_team()?;
    ctx.log(&format!(
        "startup ok: mode={} adaptive={} battle_iters={} preview_iters={} initial_team={}",
        ctx.args.mode, ctx.adaptive_battle, ctx.battle_iters, ctx.preview_iters, initial_team.label
    ));

    let ws_url = normalize_ws_url(&ctx.args.server);
    let mut drivers: HashMap<String, BattleDriver> = HashMap::new();
    let mut battle_guards: HashMap<String, MatchGuard> = HashMap::new();
    let mut pending_accept_guard: Option<(MatchGuard, Instant, String)> = None;
    let mut battle_idx: u64 = 0;
    let mut current_team: Option<ChosenTeam> = Some(initial_team);
    let mut reconnect_delay_ms: u64 = RECONNECT_MS;
    let mut last_connect_err_log: Option<Instant> = None;

    let is_shutdown = || control.as_ref().map(ServiceControl::is_shutdown).unwrap_or(false);
    let is_draining = || control.as_ref().map(ServiceControl::is_draining).unwrap_or(false);
    let sleep_ctrl = |dur: Duration| -> bool {
        match control.as_ref() {
            Some(c) => c.sleep_interruptible(dur),
            None => {
                std::thread::sleep(dur);
                true
            }
        }
    };

    loop {
        if is_shutdown() || (ctx.args.games > 0 && ctx.games_done >= ctx.args.games) {
            break;
        }
        if last_connect_err_log.is_none() {
            ctx.log(&format!("connecting to {ws_url}"));
        }
        let (mut ws, _) = match connect(&ws_url) {
            Ok(pair) => {
                last_connect_err_log = None;
                pair
            }
            Err(e) => {
                let should_log = last_connect_err_log
                    .map(|t| t.elapsed() >= Duration::from_secs(60))
                    .unwrap_or(true);
                if should_log {
                    ctx.log(&format!(
                        "connect failed ({e}); retrying in {reconnect_delay_ms}ms"
                    ));
                    last_connect_err_log = Some(Instant::now());
                }
                if !sleep_ctrl(Duration::from_millis(reconnect_delay_ms)) {
                    break;
                }
                reconnect_delay_ms = (reconnect_delay_ms * 2).min(30_000);
                continue;
            }
        };
        set_ws_timeouts(&mut ws, Duration::from_millis(50), WS_WRITE_TIMEOUT);
        ctx.log("socket open");

        let mut challstr = String::new();
        let mut logged_in = false;
        let mut _connected_guard: Option<ConnectedGuard> = None;
        let mut tried_assertion = false;
        let mut dynamic_open_authed = !ctx.dynamic_open;
        let mut dynamic_open_auth_deadline: Option<Instant> = None;
        let mut pending_challenges: HashMap<String, String> = HashMap::new();
        let mut outgoing_to = String::new();
        let mut last_challenge_at = Instant::now() - Duration::from_secs(60);
        let mut last_tick = Instant::now();
        let mut last_rx = Instant::now();
        let mut last_ping_sent: Option<Instant> = None;
        let mut awaiting_pong = false;

        'conn: loop {
            if is_shutdown() || (ctx.args.games > 0 && ctx.games_done >= ctx.args.games) {
                let _ = ws.close(None);
                break 'conn;
            }

            if let Some(dl) = dynamic_open_auth_deadline {
                if !dynamic_open_authed && Instant::now() >= dl {
                    let msg = "dynamic-open authentication timed out; verify server plugin and NC2000_DYNAMIC_OPEN_TOKEN";
                    if drivers.values().any(|d| !d.ended) {
                        ctx.log(&format!("{msg}; reconnecting to preserve active battles"));
                        let _ = ws.close(None);
                        break 'conn;
                    }
                    return Err(msg.to_string());
                }
            }

            // 1. Read incoming WebSocket frames (non-blocking with 50ms timeout)
            match ws.read() {
                Ok(Message::Text(text)) => {
                    last_rx = Instant::now();
                    awaiting_pong = false;
                    last_ping_sent = None;

                    let mut room = "";
                    let mut lines_iter = text.split('\n');
                    let mut lines: Vec<&str> = Vec::new();
                    if let Some(first) = lines_iter.next() {
                        if let Some(r) = first.strip_prefix('>') {
                            room = r.trim();
                        } else {
                            lines.push(first);
                        }
                    }
                    lines.extend(lines_iter);

                    if room.starts_with("battle-") {
                        let need_create = !drivers.contains_key(room)
                            && lines.iter().any(|l| l.starts_with("|init|battle"));
                        if need_create {
                            let team = current_team
                                .clone()
                                .or_else(|| ctx.pick_next_team().ok());
                            let Some(team) = team else {
                                ctx.log(&format!("[{room}] no own team available for battle"));
                                continue;
                            };
                            drivers.insert(
                                room.to_string(),
                                BattleDriver::new(
                                    &ctx.args.name,
                                    room.to_string(),
                                    battle_idx,
                                    team,
                                ),
                            );
                            if let Some(ctrl) = control.as_ref() {
                                battle_guards.insert(room.to_string(), ctrl.enter_match());
                            }
                            pending_accept_guard = None;
                            battle_idx += 1;
                        }
                        if let Some(driver) = drivers.get_mut(room) {
                            match handle_battle_frame(&mut ctx, driver, &lines, &mut ws) {
                                Ok(()) => {
                                    if driver.ended {
                                        battle_guards.remove(room);
                                    }
                                }
                                Err(BattleErr::WsSend(e)) => {
                                    ctx.log(&format!("[{room}] {e}; reconnecting"));
                                    let _ = ws.close(None);
                                    break 'conn;
                                }
                                Err(BattleErr::Room(e)) => {
                                    ctx.desyncs += 1;
                                    ctx.log(&format!("[{room}] room error: {e}"));
                                    driver.pending_req = None;
                                    driver.req_received_at = None;
                                }
                            }
                        }
                    } else {
                        for line in lines {
                            if !line.starts_with('|') {
                                continue;
                            }
                            let rest_all = &line[1..];
                            let (cmd, rest) = match rest_all.find('|') {
                                Some(i) => (&rest_all[..i], &rest_all[i + 1..]),
                                None => (rest_all, ""),
                            };
                            match cmd {
                                "challstr" => {
                                    challstr = rest.to_string();
                                    match perform_login(&ctx, &challstr) {
                                        Ok(trn) => {
                                            if let Err(e) = send_ws_text(&mut ws, &trn) {
                                                ctx.log(&format!("{e}; reconnecting"));
                                                let _ = ws.close(None);
                                                break 'conn;
                                            }
                                        }
                                        Err(LoginErr::Transient(e)) => {
                                            ctx.log(&format!("transient login error ({e}); reconnecting"));
                                            let _ = ws.close(None);
                                            break 'conn;
                                        }
                                        Err(LoginErr::Fatal(e)) => {
                                            if drivers.values().any(|d| !d.ended) {
                                                ctx.log(&format!(
                                                    "login error during reconnect ({e}); retrying"
                                                ));
                                                let _ = ws.close(None);
                                                break 'conn;
                                            }
                                            return Err(e);
                                        }
                                    }
                                }
                                "updateuser" => {
                                    let mut parts = rest.split('|');
                                    let raw_name = parts.next().unwrap_or("");
                                    let named = parts.next().unwrap_or("");
                                    if named == "1"
                                        && toid(raw_name) == toid(&ctx.args.name)
                                        && !logged_in
                                    {
                                        logged_in = true;
                                        reconnect_delay_ms = RECONNECT_MS;
                                        if let Some(ctrl) = control.as_ref() {
                                            _connected_guard = Some(ctrl.enter_ps_connected());
                                        }
                                        ctx.log(&format!("logged in as {}", raw_name.trim()));
                                        if ctx.dynamic_open {
                                            dynamic_open_authed = false;
                                            let tok = ctx.args.dynamic_open_token.trim();
                                            if let Err(e) =
                                                send_ws_text(&mut ws, &format!("|/nc2000botauth {tok}"))
                                            {
                                                ctx.log(&format!("{e}; reconnecting"));
                                                let _ = ws.close(None);
                                                break 'conn;
                                            }
                                            ctx.log("authenticating dynamic-open connection");
                                            dynamic_open_auth_deadline =
                                                Some(Instant::now() + Duration::from_secs(5));
                                        }
                                        if !ctx.args.no_lobby && !ctx.args.lobby.is_empty() {
                                            if let Err(e) = send_ws_text(
                                                &mut ws,
                                                &format!("|/join {}", ctx.args.lobby),
                                            ) {
                                                ctx.log(&format!("{e}; reconnecting"));
                                                let _ = ws.close(None);
                                                break 'conn;
                                            }
                                        }
                                        let mut rejoin_send_err = None;
                                        for (r, d) in drivers.iter_mut() {
                                            if !d.ended {
                                                d.awaiting_replay = true;
                                                if let Err(e) =
                                                    send_ws_text(&mut ws, &format!("|/join {r}"))
                                                {
                                                    rejoin_send_err = Some(e);
                                                    break;
                                                }
                                                ctx.log(&format!("rejoining {r}"));
                                            }
                                        }
                                        if let Some(e) = rejoin_send_err {
                                            ctx.log(&format!("{e}; reconnecting"));
                                            let _ = ws.close(None);
                                            break 'conn;
                                        }
                                    }
                                }
                                "nc2000botauth" => {
                                    if ctx.dynamic_open {
                                        let mut parts = rest.split('|');
                                        let status = parts.next().unwrap_or("");
                                        let detail = parts.next().unwrap_or("");
                                        if status == "ok" {
                                            dynamic_open_authed = true;
                                            dynamic_open_auth_deadline = None;
                                            ctx.log("dynamic-open connection authenticated");
                                        } else {
                                            let msg =
                                                format!("dynamic-open authentication failed: {detail}");
                                            if drivers.values().any(|d| !d.ended) {
                                                ctx.log(&format!("{msg}; reconnecting"));
                                                let _ = ws.close(None);
                                                break 'conn;
                                            }
                                            return Err(msg);
                                        }
                                    }
                                }
                                "nametaken" => {
                                    let msg = rest.split('|').nth(1).unwrap_or(rest);
                                    if ctx.args.password.is_empty() && !tried_assertion {
                                        tried_assertion = true;
                                        ctx.log(&format!(
                                            "bare guest login refused ({msg}); trying login server"
                                        ));
                                        match guest_assertion_login(&ctx, &challstr) {
                                            Ok(trn) => {
                                                if let Err(e) = send_ws_text(&mut ws, &trn) {
                                                    ctx.log(&format!("{e}; reconnecting"));
                                                    let _ = ws.close(None);
                                                    break 'conn;
                                                }
                                            }
                                            Err(LoginErr::Transient(e)) => {
                                                ctx.log(&format!(
                                                    "transient guest assertion error ({e}); reconnecting"
                                                ));
                                                let _ = ws.close(None);
                                                break 'conn;
                                            }
                                            Err(LoginErr::Fatal(e)) => {
                                                if drivers.values().any(|d| !d.ended) {
                                                    ctx.log(&format!(
                                                        "guest assertion error during reconnect ({e}); retrying"
                                                    ));
                                                    let _ = ws.close(None);
                                                    break 'conn;
                                                }
                                                return Err(e);
                                            }
                                        }
                                    } else {
                                        let err_msg = format!("login failed: {msg}");
                                        if drivers.values().any(|d| !d.ended) {
                                            ctx.log(&format!(
                                                "{err_msg} during reconnect; retrying"
                                            ));
                                            let _ = ws.close(None);
                                            break 'conn;
                                        }
                                        return Err(err_msg);
                                    }
                                }
                                "updatechallenges" => {
                                    if let Ok(v) = serde_json::from_str::<Value>(rest) {
                                        if let Some(obj) =
                                            v.get("challengesFrom").and_then(Value::as_object)
                                        {
                                            pending_challenges.clear();
                                            for (k, fv) in obj {
                                                if let Some(f) = fv.as_str() {
                                                    pending_challenges
                                                        .insert(toid(k), toid(f));
                                                }
                                            }
                                        }
                                    }
                                }
                                "pm" => {
                                    let parts: Vec<&str> = rest.split('|').collect();
                                    if parts.len() >= 3 {
                                        let u1 = toid(parts[0]);
                                        let u2 = toid(parts[1]);
                                        let msg = parts[2..].join("|");
                                        if let Some(after) = msg.strip_prefix("/challenge") {
                                            let fmt = after
                                                .trim()
                                                .split('|')
                                                .next()
                                                .unwrap_or("")
                                                .trim();
                                            let me = toid(&ctx.args.name);
                                            if fmt.is_empty() {
                                                if u1 != me {
                                                    pending_challenges.remove(&u1);
                                                }
                                                if u2 != me {
                                                    pending_challenges.remove(&u2);
                                                }
                                                if outgoing_to == u1 || outgoing_to == u2 {
                                                    outgoing_to.clear();
                                                }
                                                if let Some((_, _, ref accepted_from)) =
                                                    pending_accept_guard
                                                {
                                                    if *accepted_from == u1 || *accepted_from == u2
                                                    {
                                                        pending_accept_guard = None;
                                                    }
                                                }
                                            } else if u1 == me {
                                                outgoing_to = u2;
                                            } else if u2 == me {
                                                pending_challenges.insert(u1, toid(fmt));
                                            }
                                        }
                                    }
                                }
                                "popup" => {
                                    ctx.log(&format!("popup: {}", rest.replace("||", " / ")));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Ok(Message::Ping(payload)) => {
                    last_rx = Instant::now();
                    awaiting_pong = false;
                    last_ping_sent = None;
                    if let Err(e) = ws.send(Message::Pong(payload)) {
                        ctx.log(&format!("websocket pong send error ({e}); reconnecting"));
                        let _ = ws.close(None);
                        break 'conn;
                    }
                }
                Ok(Message::Pong(_)) => {
                    last_rx = Instant::now();
                    awaiting_pong = false;
                    last_ping_sent = None;
                }
                Ok(Message::Close(_)) => {
                    ctx.log("socket closed by server");
                    break 'conn;
                }
                Ok(_) => {
                    last_rx = Instant::now();
                }
                Err(tungstenite::Error::Io(ref e))
                    if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(e) => {
                    ctx.log(&format!("socket read error ({e}); reconnecting"));
                    break 'conn;
                }
            }

            // 2. Drive any pending debounced battle actions
            let now = Instant::now();
            let ready_rooms: Vec<String> = drivers
                .iter()
                .filter(|(_, d)| {
                    !d.ended
                        && d.pending_req.is_some()
                        && d.act_deadline.map(|dl| now >= dl).unwrap_or(false)
                })
                .map(|(r, _)| r.clone())
                .collect();
            let mut ws_broken = false;
            for room in ready_rooms {
                if let Some(driver) = drivers.get_mut(&room) {
                    driver.act_deadline = None;
                    match act_battle(&mut ctx, driver, &mut ws) {
                        Ok(()) => {}
                        Err(BattleErr::WsSend(e)) => {
                            ctx.log(&format!("[{room}] {e}; reconnecting"));
                            ws_broken = true;
                            break;
                        }
                        Err(BattleErr::Room(e)) => {
                            ctx.desyncs += 1;
                            ctx.log(&format!("[{room}] battle error: {e}"));
                            driver.pending_req = None;
                            driver.req_received_at = None;
                        }
                    }
                }
            }
            if ws_broken {
                let _ = ws.close(None);
                break 'conn;
            }

            // 3. Periodic tick: keepalive ping, cleanup finished rooms, accept/issue challenges
            if now.duration_since(last_tick) >= Duration::from_secs(1) {
                last_tick = now;
                if awaiting_pong {
                    if last_ping_sent
                        .map(|t| now.duration_since(t) >= WS_PONG_TIMEOUT)
                        .unwrap_or(false)
                    {
                        ctx.log("websocket pong timed out; reconnecting");
                        let _ = ws.close(None);
                        break 'conn;
                    }
                } else if now.duration_since(last_rx) >= WS_PING_IDLE {
                    if let Err(e) = ws.send(Message::Ping(Vec::new())) {
                        ctx.log(&format!("websocket ping send error ({e}); reconnecting"));
                        let _ = ws.close(None);
                        break 'conn;
                    }
                    awaiting_pong = true;
                    last_ping_sent = Some(now);
                }

                drivers.retain(|r, d| {
                    let drop_it = d.ended
                        && d.ended_at
                            .map(|t| now.duration_since(t) >= Duration::from_secs(5))
                            .unwrap_or(false);
                    if drop_it {
                        battle_guards.remove(r);
                    }
                    !drop_it
                });
                if let Some((_, since, _)) = &pending_accept_guard {
                    if now.duration_since(*since) >= Duration::from_secs(15) {
                        pending_accept_guard = None;
                    }
                }
                let active_battles = drivers.values().filter(|d| !d.ended).count();
                if logged_in
                    && dynamic_open_authed
                    && active_battles == 0
                    && pending_accept_guard.is_none()
                    && !is_draining()
                    && (ctx.args.games == 0 || ctx.games_done < ctx.args.games)
                {
                    if !ctx.args.challenge.is_empty() {
                        if !outgoing_to.is_empty() {
                            if now.duration_since(last_challenge_at) >= Duration::from_secs(30) {
                                if let Err(e) = send_ws_text(
                                    &mut ws,
                                    &format!("|/cancelchallenge {outgoing_to}"),
                                ) {
                                    ctx.log(&format!("{e}; reconnecting"));
                                    let _ = ws.close(None);
                                    break 'conn;
                                }
                                outgoing_to.clear();
                            }
                        } else if now.duration_since(last_challenge_at) >= Duration::from_secs(8) {
                            last_challenge_at = now;
                            let team = match ctx.pick_next_team() {
                                Ok(t) => t,
                                Err(e) => {
                                    ctx.log(&format!("warning: failed to load own team: {e}"));
                                    continue;
                                }
                            };
                            let packed = pack_team(&team.sets);
                            if let Err(e) = send_ws_text(&mut ws, &format!("|/utm {packed}"))
                                .and_then(|()| {
                                    send_ws_text(
                                        &mut ws,
                                        &format!(
                                            "|/challenge {}, {}",
                                            ctx.args.challenge, ctx.args.format
                                        ),
                                    )
                                })
                            {
                                ctx.log(&format!("{e}; reconnecting"));
                                let _ = ws.close(None);
                                break 'conn;
                            }
                            ctx.log(&format!(
                                "challenging {} ({}, team {})",
                                ctx.args.challenge, ctx.args.format, team.label
                            ));
                            current_team = Some(team);
                        }
                    } else if !ctx.args.accept.is_empty() {
                        let accept_any = ctx.args.accept.eq_ignore_ascii_case("any");
                        let allowed: Vec<String> = if accept_any {
                            Vec::new()
                        } else {
                            ctx.args.accept.split(',').map(toid).collect()
                        };
                        let want_fmt = toid(&ctx.args.format);
                        let candidate = pending_challenges
                            .iter()
                            .find(|(from, fmt)| {
                                **fmt == want_fmt && (accept_any || allowed.contains(*from))
                            })
                            .map(|(from, _)| from.clone());
                        if let Some(from) = candidate {
                            // Hold MatchGuard BEFORE re-checking drain & sending /accept so
                            // drain cannot acknowledge zero active matches before |init|battle arrives.
                            let guard = control.as_ref().map(ServiceControl::enter_match);
                            if is_draining() {
                                drop(guard);
                            } else {
                                let team = match ctx.pick_next_team() {
                                    Ok(t) => t,
                                    Err(e) => {
                                        drop(guard);
                                        ctx.log(&format!("warning: failed to load own team: {e}"));
                                        continue;
                                    }
                                };
                                let packed = pack_team(&team.sets);
                                if let Err(e) = send_ws_text(&mut ws, &format!("|/utm {packed}"))
                                    .and_then(|()| {
                                        send_ws_text(&mut ws, &format!("|/accept {from}"))
                                    })
                                {
                                    drop(guard);
                                    ctx.log(&format!("{e}; reconnecting"));
                                    let _ = ws.close(None);
                                    break 'conn;
                                }
                                ctx.log(&format!("accepting {from} (team {})", team.label));
                                current_team = Some(team);
                                pending_challenges.remove(&from);
                                if let Some(g) = guard {
                                    pending_accept_guard = Some((g, Instant::now(), from));
                                }
                            }
                        }
                    }
                }
            }
        }

        drop(_connected_guard);
        if is_shutdown() || (ctx.args.games > 0 && ctx.games_done >= ctx.args.games) {
            break;
        }
        if !sleep_ctrl(Duration::from_millis(reconnect_delay_ms)) {
            break;
        }
        reconnect_delay_ms = (reconnect_delay_ms * 2).min(30_000);
    }
    drop(pending_accept_guard);
    drop(battle_guards);

    let summary = json!({
        "ok": ctx.rejections == 0 && ctx.desyncs == 0,
        "client": "ps",
        "games": ctx.games_done,
        "W": ctx.wins,
        "L": ctx.losses,
        "T": ctx.ties,
        "turns": ctx.total_turns,
        "decisions": ctx.total_decisions,
        "rejections": ctx.rejections,
        "desyncs": ctx.desyncs,
    });
    safe_println(&summary.to_string());
    if ctx.rejections > 0 || ctx.desyncs > 0 {
        return Err(format!(
            "ps run completed with {} rejections and {} desyncs",
            ctx.rejections, ctx.desyncs
        ));
    }
    Ok(())
}

fn login_http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(LOGIN_CONNECT_TIMEOUT)
        .timeout(LOGIN_OVERALL_TIMEOUT)
        .build()
}

fn perform_login(ctx: &RuntimeCtx, challstr: &str) -> Result<String, LoginErr> {
    if ctx.args.password.is_empty() {
        return Ok(format!("|/trn {}", ctx.args.name));
    }
    let url = format!("{}/api/login", ctx.args.loginserver.trim_end_matches('/'));
    let body = format!(
        "name={}&pass={}&challstr={}",
        urlencode(&ctx.args.name),
        urlencode(&ctx.args.password),
        urlencode(challstr)
    );
    let agent = login_http_agent();
    let resp = agent
        .post(&url)
        .set("Content-Type", "application/x-www-form-urlencoded; charset=UTF-8")
        .send_string(&body)
        .map_err(|e| match e {
            ureq::Error::Status(code, _) if code < 500 && code != 429 => {
                LoginErr::Fatal(format!("login server HTTP {code}"))
            }
            other => LoginErr::Transient(format!("login server request failed: {other}")),
        })?;
    let text = resp
        .into_string()
        .map_err(|e| LoginErr::Transient(format!("login server body read failed: {e}")))?;
    let json_text = text.strip_prefix(']').unwrap_or(&text);
    let v: Value = serde_json::from_str(json_text)
        .map_err(|e| LoginErr::Transient(format!("parse login response: {e}")))?;
    let assertion = v
        .get("assertion")
        .and_then(Value::as_str)
        .unwrap_or("");
    if assertion.is_empty() || assertion.starts_with(';') {
        return Err(LoginErr::Fatal(format!("login failed: {assertion}")));
    }
    Ok(format!("|/trn {},0,{assertion}", ctx.args.name))
}

fn guest_assertion_login(ctx: &RuntimeCtx, challstr: &str) -> Result<String, LoginErr> {
    let url = format!(
        "{}/api/getassertion?userid={}&challstr={}",
        ctx.args.loginserver.trim_end_matches('/'),
        toid(&ctx.args.name),
        urlencode(challstr)
    );
    let agent = login_http_agent();
    let resp = agent.get(&url).call().map_err(|e| match e {
        ureq::Error::Status(code, _) if code < 500 && code != 429 => {
            LoginErr::Fatal(format!("guest assertion HTTP {code}"))
        }
        other => LoginErr::Transient(format!("guest assertion request failed: {other}")),
    })?;
    let assertion = resp
        .into_string()
        .map_err(|e| LoginErr::Transient(format!("guest assertion read failed: {e}")))?;
    if assertion.starts_with(';') {
        return Err(LoginErr::Fatal(format!(
            "guest assertion refused ({assertion}); use --password for registered accounts"
        )));
    }
    Ok(format!("|/trn {},0,{assertion}", ctx.args.name))
}

fn handle_battle_frame(
    ctx: &mut RuntimeCtx,
    driver: &mut BattleDriver,
    lines: &[&str],
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
) -> Result<(), BattleErr> {
    if driver.ended {
        return Ok(());
    }
    if lines.first().copied() == Some("|init|battle") && driver.initialized {
        driver.reset_for_rejoin();
        ctx.log(&format!("[{}] rejoined; rebuilding from room replay", driver.room));
    }
    driver.initialized = true;
    let mut saw_battle_event = false;
    for &line in lines {
        if handle_battle_line(ctx, driver, line, ws)? {
            saw_battle_event = true;
        }
    }
    if ctx.args.timer && !driver.timer_sent && !ctx.args.random {
        driver.timer_sent = true;
        send_ws_text(ws, &format!("{}|/timer on", driver.room)).map_err(BattleErr::WsSend)?;
    }
    if !driver.ended
        && driver.pending_req.is_some()
        && (saw_battle_event || driver.act_deadline.is_none())
    {
        let now = Instant::now();
        let base = *driver.req_received_at.get_or_insert(now);
        let capped = (now + Duration::from_millis(DEBOUNCE_MS))
            .min(base + Duration::from_millis(MAX_DEBOUNCE_CAP_MS));
        driver.act_deadline = Some(capped);
    }
    Ok(())
}

/// Returns `Ok(true)` when `line` is a battle-relevant protocol event (not chat/join noise).
fn handle_battle_line(
    ctx: &mut RuntimeCtx,
    driver: &mut BattleDriver,
    line: &str,
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
) -> Result<bool, BattleErr> {
    if !line.starts_with('|') {
        return Ok(false);
    }
    if let Some(packed) = line.strip_prefix("|nc2000openteam|") {
        if ctx.dynamic_open {
            match unpack_team(packed, &ctx.dex)
                .and_then(|s| canonicalize_sets(&s, &ctx.dex, &ctx.learnsets, Ruleset::PsStadium2))
            {
                Ok(sets) => {
                    if let Some(agent) = driver.agent.as_mut() {
                        if let Err(e) = agent.pin_opponent(&ctx.dex, sets.clone()) {
                            driver.opp_pinned = false;
                            return Err(BattleErr::Room(format!(
                                "open-mode pin_opponent failed: {e}"
                            )));
                        }
                        driver.opp_pinned = true;
                    }
                    driver.dynamic_opp_sets = Some(sets);
                    ctx.log(&format!("[{}] received dynamic-open opponent team", driver.room));
                }
                Err(e) => {
                    driver.opp_pinned = false;
                    return Err(BattleErr::Room(format!(
                        "failed to decode |nc2000openteam|: {e}"
                    )));
                }
            }
            return Ok(true);
        }
        return Ok(false);
    }
    let parts: Vec<&str> = line.split('|').collect();
    let cmd = *parts.get(1).unwrap_or(&"");
    match cmd {
        "request" => {
            if let Some(j) = line.strip_prefix("|request|") {
                if !j.is_empty() && j != "null" {
                    driver.pending_req = Some(j.to_string());
                    driver.req_received_at = Some(Instant::now());
                    driver.last_req = Some(j.to_string());
                    driver.err_recoveries = 0;
                    driver.sentchoice = None;
                    driver.retries = 0;
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        "sentchoice" => {
            driver.sentchoice = line
                .strip_prefix("|sentchoice|")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            return Ok(true);
        }
        "error" => {
            ctx.rejections += 1;
            ctx.log(&format!("[{}] REJECTED: {line}", driver.room));
            driver.allow_same_turn_move = true;
            let low = line.to_ascii_lowercase();
            if line.contains("[Unavailable choice]")
                || low.contains("nothing to choose")
                || low.contains("not your turn")
                || low.contains("already ended")
            {
                return Ok(false);
            }
            if driver.pending_req.is_none() {
                if let Some(last) = driver.last_req.clone() {
                    driver.err_recoveries += 1;
                    if driver.err_recoveries > 2 {
                        let rqid = serde_json::from_str::<Value>(&last)
                            .ok()
                            .and_then(|v| v.get("rqid").cloned());
                        let suffix = rqid
                            .map(|r| format!("|{r}"))
                            .unwrap_or_default();
                        send_ws_text(
                            ws,
                            &format!("{}|/choose default{suffix}", driver.room),
                        )
                        .map_err(BattleErr::WsSend)?;
                        return Ok(true);
                    }
                    driver.pending_req = Some(last);
                    driver.req_received_at = Some(Instant::now());
                    driver.act_deadline = Some(Instant::now() + Duration::from_millis(DEBOUNCE_MS));
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        "player" => {
            // |player|p1|NAME|AVATAR|RATING
            let p_name = *parts.get(3).unwrap_or(&"");
            if !p_name.is_empty() && toid(p_name) != toid(&ctx.args.name) {
                driver.foe_name = Some(p_name.to_string());
            }
        }
        "turn" => {
            if let Some(t) = parts.get(2).and_then(|s| s.parse::<u16>().ok()) {
                driver.turn = t;
            }
            driver.side_pending_bp = [false, false];
        }
        "teampreview" => {
            driver.saw_preview_line = true;
        }
        "switch" | "drag" => {
            let subj = *parts.get(2).unwrap_or(&"");
            let s = if subj.starts_with("p2") {
                Some(1)
            } else if subj.starts_with("p1") {
                Some(0)
            } else {
                None
            };
            if let Some(s) = s {
                driver.side_active_fainted[s] = false;
                driver.side_pending_bp[s] = false;
            }
        }
        "faint" => {
            let subj = *parts.get(2).unwrap_or(&"");
            let s = if subj.starts_with("p2") {
                Some(1)
            } else if subj.starts_with("p1") {
                Some(0)
            } else {
                None
            };
            if let Some(s) = s {
                driver.faints_seen[s] += 1;
                driver.side_active_fainted[s] = true;
                driver.side_pending_bp[s] = false;
            }
        }
        "move" => {
            let subj = *parts.get(2).unwrap_or(&"");
            let s = if subj.starts_with("p2") {
                Some(1)
            } else if subj.starts_with("p1") {
                Some(0)
            } else {
                None
            };
            if let Some(s) = s {
                let move_id = toid(parts.get(3).copied().unwrap_or(""));
                let from_tag = parts.iter().find_map(|p| p.strip_prefix("[from] "));
                let from_move = from_tag
                    .map(|t| toid(t.trim_start_matches("move:").trim()))
                    .unwrap_or_default();
                let called = !from_move.is_empty() && from_move != move_id;
                if move_id == "batonpass" {
                    driver.side_pending_bp[s] = true;
                } else if !called {
                    driver.side_pending_bp[s] = false;
                }
            }
        }
        "-fail" | "-miss" => {
            let subj = *parts.get(2).unwrap_or(&"");
            let s = if subj.starts_with("p2") {
                Some(1)
            } else if subj.starts_with("p1") {
                Some(0)
            } else {
                None
            };
            if let Some(s) = s {
                driver.side_pending_bp[s] = false;
            }
        }
        "win" | "tie" => {
            let res = if cmd == "tie" {
                "T".to_string()
            } else {
                let winner = *parts.get(2).unwrap_or(&"");
                if toid(winner) == toid(&ctx.args.name) {
                    "W".to_string()
                } else {
                    "L".to_string()
                }
            };
            driver.result = Some(res);
        }
        "noinit" | "deinit" | "expire" => {
            if !driver.ended {
                driver.ended = true;
                driver.ended_at = Some(Instant::now());
                driver.agent = None;
                ctx.log(&format!("[{}] room ended ({cmd})", driver.room));
            }
            return Ok(false);
        }
        _ => {}
    }

    if is_noise_cmd(cmd) {
        return Ok(false);
    }
    driver.line_buffer.push(line.to_string());
    driver.visible_lines.push(line.to_string());
    if cmd == "win" || cmd == "tie" {
        finalize_battle(ctx, driver, ws)?;
    }
    Ok(true)
}

fn act_battle(
    ctx: &mut RuntimeCtx,
    driver: &mut BattleDriver,
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
) -> Result<(), BattleErr> {
    if driver.ended {
        return Ok(());
    }
    let Some(req_str) = driver.pending_req.clone() else {
        return Ok(());
    };
    let req: Value = match serde_json::from_str(&req_str) {
        Ok(v) => v,
        Err(_) => {
            driver.pending_req = None;
            driver.req_received_at = None;
            return Ok(());
        }
    };

    if let Some(why) = driver.request_wait_reason(&req) {
        driver.retries += 1;
        if driver.retries > 100 {
            ctx.desyncs += 1;
            ctx.log(&format!("[{}] DESYNC: gave up waiting ({why})", driver.room));
            driver.pending_req = None;
            driver.req_received_at = None;
            return Ok(());
        }
        driver.act_deadline = Some(Instant::now() + Duration::from_millis(DEBOUNCE_MS));
        return Ok(());
    }

    let side = if req
        .get("side")
        .and_then(|s| s.get("id"))
        .and_then(Value::as_str)
        == Some("p2")
    {
        1
    } else {
        0
    };
    driver.side = Some(side);

    let rqid = req.get("rqid").cloned();
    let is_preview = req
        .get("teamPreview")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let is_force_switch = req.get("forceSwitch").is_some();

    if ctx.args.random {
        driver.pending_req = None;
        driver.req_received_at = None;
        driver.retries = 0;
        if req.get("wait").and_then(Value::as_bool).unwrap_or(false) {
            return Ok(());
        }
        if driver.sentchoice.is_some() {
            return Ok(());
        }
        driver.decisions += 1;
        ctx.total_decisions += 1;
        let choice = random_choice(&req, &mut ctx.rng);
        if !is_preview && !is_force_switch {
            driver.last_move_act_turn = driver.turn;
            driver.allow_same_turn_move = false;
        }
        let suffix = rqid.as_ref().map(|r| format!("|{r}")).unwrap_or_default();
        send_ws_text(ws, &format!("{}|/choose {choice}{suffix}", driver.room))
            .map_err(BattleErr::WsSend)?;
        record_ps_decision(ctx, driver, &req, &choice, None, None, None, "random", 0, 0);
        return Ok(());
    }

    // Dynamic-open: wait briefly if team preview arrives before |nc2000openteam|,
    // and never silently fall back to playing blind in open mode.
    if ctx.dynamic_open && driver.dynamic_opp_sets.is_none() {
        if driver.retries < 50 {
            driver.retries += 1;
            driver.act_deadline = Some(Instant::now() + Duration::from_millis(DEBOUNCE_MS));
            return Ok(());
        }
        driver.pending_req = None;
        driver.req_received_at = None;
        return Err(BattleErr::Room(
            "dynamic-open opponent team |nc2000openteam| not received; refusing to play blind"
                .to_string(),
        ));
    }

    // Ensure searcher exists
    if driver.agent.is_none() {
        let cfg = RmConfig {
            c: ctx.search_c,
            ..RmConfig::default()
        };
        let seed = if ctx.seed_pinned {
            let mut z = ctx
                .base_seed
                .wrapping_add(driver.battle_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        } else {
            os_entropy_u64()
        };
        driver.agent_seed = seed;
        let mut agent = ProtocolAgent::new(&ctx.dex, side, ctx.meta_pool.clone(), cfg, seed);
        agent.set_own_team(driver.own_team.sets.clone());
        if let Some(opp) = driver
            .dynamic_opp_sets
            .as_ref()
            .or(ctx.static_opp_sets.as_ref())
        {
            agent.pin_opponent(&ctx.dex, opp.clone()).map_err(|e| {
                BattleErr::Room(format!("open-mode pin_opponent failed: {e}"))
            })?;
            driver.opp_pinned = true;
        }
        if let Some(p) = &ctx.belief_prior {
            agent.set_belief_prior(Arc::clone(p));
        }
        if let Some(p) = &ctx.pick_prior {
            agent.set_pick_prior(Arc::clone(p));
        }
        driver.agent = Some(agent);
    }

    if (ctx.dynamic_open || ctx.static_opp_sets.is_some()) && !driver.opp_pinned {
        driver.pending_req = None;
        driver.req_received_at = None;
        return Err(BattleErr::Room(
            "open-mode opponent team is not pinned; refusing to play blind".to_string(),
        ));
    }

    let agent = driver.agent.as_mut().unwrap();
    for line in driver.line_buffer.drain(..) {
        agent.push_line(&ctx.dex, &line);
    }
    let owes = match agent.on_request(&ctx.dex, &req_str) {
        Ok(o) => o,
        Err(e) => {
            driver.agent = None;
            driver.opp_pinned = false;
            driver.line_buffer = driver.visible_lines.clone();
            driver.retries += 1;
            if driver.retries > 100 {
                ctx.desyncs += 1;
                ctx.log(&format!("[{}] DESYNC onRequest: {e}", driver.room));
                driver.pending_req = None;
                driver.req_received_at = None;
                return Ok(());
            }
            driver.act_deadline = Some(Instant::now() + Duration::from_millis(DEBOUNCE_MS));
            return Ok(());
        }
    };
    driver.pending_req = None;
    driver.req_received_at = None;
    driver.retries = 0;

    if !owes {
        return Ok(());
    }
    if let Some(sc) = &driver.sentchoice {
        ctx.log(&format!(
            "[{}] already answered (sentchoice={sc}); skipping resend",
            driver.room
        ));
        return Ok(());
    }

    driver.decisions += 1;
    ctx.total_decisions += 1;

    let t0 = Instant::now();
    let done_iters = if is_preview {
        agent.step(&ctx.dex, ctx.preview_iters).map_err(BattleErr::Room)?
    } else if ctx.adaptive_battle {
        agent
            .step_adaptive_battle(&ctx.dex, ctx.battle_iters)
            .map_err(BattleErr::Room)?
    } else {
        agent.step(&ctx.dex, ctx.battle_iters).map_err(BattleErr::Room)?
    };
    let choice = agent
        .best(&ctx.dex)
        .ok_or_else(|| BattleErr::Room("searcher returned no choice".to_string()))?;
    let think_ms = t0.elapsed().as_millis() as u64;

    if !is_preview && !is_force_switch {
        driver.last_move_act_turn = driver.turn;
        driver.allow_same_turn_move = false;
    }
    let suffix = rqid.as_ref().map(|r| format!("|{r}")).unwrap_or_default();
    send_ws_text(ws, &format!("{}|/choose {choice}{suffix}", driver.room))
        .map_err(BattleErr::WsSend)?;

    let root_policy: Option<Value> = serde_json::from_str(&agent.root_policy(&ctx.dex)).ok();
    let belief_info: Option<Value> = serde_json::from_str(&agent.belief_info()).ok();
    let state_view = agent.battle().map(|b| state_view_json(&ctx.dex, b));
    record_ps_decision(
        ctx,
        driver,
        &req,
        &choice,
        root_policy,
        belief_info,
        state_view,
        if ctx.adaptive_battle && !is_preview {
            "adaptive"
        } else {
            "search"
        },
        done_iters,
        think_ms,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_ps_decision(
    ctx: &RuntimeCtx,
    driver: &mut BattleDriver,
    req: &Value,
    choice: &str,
    root_policy: Option<Value>,
    belief_info: Option<Value>,
    state_view: Option<Value>,
    driver_kind: &str,
    iterations: u32,
    think_ms: u64,
) {
    let Some(path) = ctx.log_decision_path(&driver.match_id) else {
        return;
    };
    let rqid_key = req
        .get("rqid")
        .map(|v| v.to_string())
        .unwrap_or_else(|| format!("decision-{}", driver.decisions));
    if driver.logged_rqids.contains(&rqid_key) {
        return;
    }
    let delta = driver.visible_lines[driver.logged_line_count..].to_vec();
    let next_logged_line_count = driver.visible_lines.len();
    let opp_team = driver
        .dynamic_opp_sets
        .as_ref()
        .or(ctx.static_opp_sets.as_ref());

    let row = json!({
        "type": "decision",
        "ts": utc_now_iso(),
        "match_id": driver.match_id,
        "battle": driver.battle_idx,
        "decision": driver.decisions,
        "rqid": req.get("rqid"),
        "side": driver.side.unwrap_or(0),
        "turn": driver.turn,
        "foe": driver.foe_name,
        "format": ctx.args.format,
        "mode": ctx.args.mode,
        "driver": driver_kind,
        "search_c": ctx.search_c,
        "iterations": iterations,
        "think_ms": think_ms,
        "seed": driver.agent_seed,
        "team_label": driver.own_team.label,
        "own_team": driver.own_team.sets,
        "opp_team": opp_team,
        "request": req,
        "protocol_reset": driver.protocol_reset,
        "protocol_delta": delta,
        "submitted": choice,
        "root_policy": root_policy,
        "belief_info": belief_info,
        "state_view": state_view,
        "provenance": provenance("nc2000-bot-ps", &ctx.args.mode, "gen2stadium2"),
    });
    match append_jsonl(&path, &row) {
        Ok(()) => {
            driver.logged_rqids.insert(rqid_key);
            driver.logged_line_count = next_logged_line_count;
            driver.protocol_reset = false;
        }
        Err(e) => {
            ctx.log(&format!("warning: failed to append decision log: {e}"));
        }
    }
}

fn finalize_battle(
    ctx: &mut RuntimeCtx,
    driver: &mut BattleDriver,
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
) -> Result<(), BattleErr> {
    if driver.ended {
        return Ok(());
    }
    let result = driver.result.clone().unwrap_or_else(|| "T".to_string());
    driver.ended = true;
    driver.ended_at = Some(Instant::now());
    ctx.games_done += 1;
    match result.as_str() {
        "W" => ctx.wins += 1,
        "L" => ctx.losses += 1,
        _ => ctx.ties += 1,
    }
    ctx.total_turns += driver.turn as u64;

    if let Some(path) = ctx.log_matches_path() {
        let tail = driver.visible_lines[driver.logged_line_count..].to_vec();
        let row = json!({
            "type": "match",
            "ts": utc_now_iso(),
            "match_id": driver.match_id,
            "battle": driver.battle_idx,
            "side": driver.side.unwrap_or(0),
            "foe": driver.foe_name,
            "result": result,
            "turns": driver.turn,
            "decisions": driver.decisions,
            "team_label": driver.own_team.label,
            "own_team": driver.own_team.sets,
            "mode": ctx.args.mode,
            "protocol_reset": driver.protocol_reset,
            "protocol_tail": tail,
            "provenance": provenance("nc2000-bot-ps", &ctx.args.mode, "gen2stadium2"),
        });
        if let Err(e) = append_jsonl(&path, &row) {
            ctx.log(&format!("warning: failed to append match log: {e}"));
        }
    }

    let limit_str = if ctx.args.games == 0 {
        "unlimited".to_string()
    } else {
        ctx.args.games.to_string()
    };
    ctx.log(&format!(
        "game {}/{limit_str}: {result} in {} turns, {} decisions ({})",
        ctx.games_done, driver.turn, driver.decisions, driver.room
    ));
    driver.agent = None;
    send_ws_text(ws, &format!("{}|/leave", driver.room)).map_err(BattleErr::WsSend)?;
    Ok(())
}
