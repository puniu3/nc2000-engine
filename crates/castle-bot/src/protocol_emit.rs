//! Canonical 64B Engine -> Showdown Protocol Emitter (`P2`, `K3`, `K4`).
//!
//! Single authoritative translator from [`gen2_castle_engine::step`] (`ObsSink`) into
//! Showdown-protocol lines consumed by [`Observer::push_line`]. Replaces ad-hoc per-example
//! observation sync helpers so blind self-play, `belief_audit`, `scale_probe`, and `twin_collect`
//! share one sound, leak-free observation boundary.

use gen2_castle_engine::dex_data::{ITEM_KEYS, ITEM_NONE, MOVE_KEYS, MOVE_NONE, SPECIES_KEYS};
use gen2_castle_engine::obs::{
    CantReason, HealSource, IndirectDmgSource, ObsSink, PubSideCond, PubVol,
};
use gen2_castle_engine::state::{Status, Weather, Winner};
use gen2_castle_engine::{
    init_battle_obs, step, Action, BattleRng, BattleState, BattleStatic, MonStatic,
};

use crate::observer::{Observer, ObserverConfig};

/// Format a [`MonStatic`] as Showdown `details` (`"{species}, L{lv}[, M|, F]"`).
pub fn format_mon_details(m: &MonStatic) -> String {
    let sp = SPECIES_KEYS
        .get(m.species as usize)
        .copied()
        .unwrap_or("missingno");
    let g = match m.gender() {
        1 => ", M",
        2 => ", F",
        _ => "",
    };
    format!("{sp}, L{}{g}", m.level())
}

/// Format a [`Status`] as its Showdown protocol code (`""` for `Status::None`).
pub const fn status_code(st: Status) -> &'static str {
    match st {
        Status::Brn => "brn",
        Status::Par => "par",
        Status::Slp => "slp",
        Status::Frz => "frz",
        Status::Psn => "psn",
        Status::Tox => "tox",
        Status::Fnt => "fnt",
        Status::None => "",
    }
}

/// Format exact HP + status as a Showdown condition field (`"0 fnt"` or `"{hp}/{max}[ {st}]"`).
pub fn format_condition(hp: u16, max_hp: u16, status: Status) -> String {
    if hp == 0 || status == Status::Fnt {
        return "0 fnt".to_string();
    }
    let st = status_code(status);
    if st.is_empty() {
        format!("{hp}/{max_hp}")
    } else {
        format!("{hp}/{max_hp} {st}")
    }
}

const fn stat_key(stat: u8) -> &'static str {
    match stat {
        0 => "atk",
        1 => "def",
        2 => "spa",
        3 => "spd",
        4 => "spe",
        5 => "accuracy",
        _ => "evasion",
    }
}

const fn pub_vol_name(vol: PubVol) -> &'static str {
    match vol {
        PubVol::Confusion => "confusion",
        PubVol::Substitute => "Substitute",
        PubVol::Encore => "Encore",
        PubVol::Curse => "Curse",
        PubVol::LeechSeed => "Leech Seed",
        PubVol::Attract => "Attract",
        PubVol::Foresight => "Foresight",
        PubVol::FocusEnergy => "Focus Energy",
        PubVol::Nightmare => "Nightmare",
        PubVol::Mist => "Mist",
        PubVol::Minimize => "Minimize",
        PubVol::Perish3 => "perish3",
        PubVol::Perish2 => "perish2",
        PubVol::Perish1 => "perish1",
        PubVol::Perish0 => "perish0",
        PubVol::Trapped => "trapped",
    }
}

const fn side_cond_name(cond: PubSideCond) -> &'static str {
    match cond {
        PubSideCond::Spikes => "Spikes",
        PubSideCond::Reflect => "Reflect",
        PubSideCond::LightScreen => "Light Screen",
        PubSideCond::Safeguard => "Safeguard",
        PubSideCond::Mist => "Mist",
    }
}

/// Canonical [`ObserverConfig`] matching exact 64B Castle engine protocol output.
pub const fn castle_engine_observer_config() -> ObserverConfig {
    ObserverConfig {
        castle_exact_acc: true,
        quick_claw_announced: true,
        exact_hp_feed: true,
    }
}

/// Zero-leak Showdown protocol sink driven directly by [`gen2_castle_engine::step`].
pub struct ProtocolEmitter<'a> {
    info: &'a BattleStatic,
    active: [usize; 2],
    cur_status: [[Status; 3]; 2],
    lines: Vec<String>,
}

impl<'a> ProtocolEmitter<'a> {
    pub fn new(st: &BattleState, info: &'a BattleStatic) -> Self {
        let mut cur_status = [[Status::None; 3]; 2];
        for s in 0..2 {
            for sl in 0..3 {
                cur_status[s][sl] = st.mons[s][sl].status();
            }
        }
        Self {
            info,
            active: [st.active_idx(0), st.active_idx(1)],
            cur_status,
            lines: Vec::with_capacity(24),
        }
    }

    /// Consume the emitter and return all protocol lines produced during the transition.
    pub fn into_lines(self) -> Vec<String> {
        self.lines
    }

    pub fn lines(&self) -> &[String] {
        &self.lines
    }

    #[inline]
    fn active_ident(&self, side: usize) -> String {
        let s = side & 1;
        let sl = self.active[s];
        let sp = SPECIES_KEYS
            .get(self.info.mon(s, sl).species as usize)
            .copied()
            .unwrap_or("missingno");
        format!("p{}a: {sp}", s + 1)
    }

    #[inline]
    fn slot_ident(&self, side: usize, slot: usize) -> String {
        let s = side & 1;
        let sp = SPECIES_KEYS
            .get(self.info.mon(s, slot).species as usize)
            .copied()
            .unwrap_or("missingno");
        format!("p{}a: {sp}", s + 1)
    }

    #[inline]
    fn active_cond(&self, side: usize, hp: u16) -> String {
        let s = side & 1;
        let sl = self.active[s];
        let max_hp = self.info.mon(s, sl).max_hp();
        let st = if hp == 0 {
            Status::Fnt
        } else {
            self.cur_status[s][sl]
        };
        format_condition(hp, max_hp, st)
    }
}

impl<'a> ObsSink for ProtocolEmitter<'a> {
    fn on_switch_ex(&mut self, side: usize, slot: usize, is_drag: bool, hp: u16, status: u8) {
        let s = side & 1;
        self.active[s] = slot;
        let st = Status::from_u8(status);
        self.cur_status[s][slot] = st;
        let m = self.info.mon(s, slot);
        let cmd = if is_drag { "drag" } else { "switch" };
        let ident = self.slot_ident(s, slot);
        let details = format_mon_details(m);
        let cond = format_condition(hp, m.max_hp(), st);
        self.lines.push(format!("|{cmd}|{ident}|{details}|{cond}"));
    }

    fn on_move(&mut self, side: usize, move_id: u8) {
        self.on_move_ex(side, move_id, false);
    }

    fn on_move_ex(&mut self, side: usize, move_id: u8, from_sleeptalk: bool) {
        if move_id == MOVE_NONE {
            return;
        }
        let s = side & 1;
        let a_ident = self.active_ident(s);
        let d_ident = self.active_ident(s ^ 1);
        let mname = MOVE_KEYS.get(move_id as usize).copied().unwrap_or("");
        if from_sleeptalk {
            self.lines
                .push(format!("|move|{a_ident}|{mname}|{d_ident}|[from] move: Sleep Talk"));
        } else {
            self.lines.push(format!("|move|{a_ident}|{mname}|{d_ident}"));
        }
    }

    fn on_cant(&mut self, side: usize, reason: CantReason) {
        let ident = self.active_ident(side);
        let tag = match reason {
            CantReason::Slp => "slp",
            CantReason::Par => "par",
            CantReason::Frz => "frz",
            CantReason::Flinch => "flinch",
            CantReason::Recharge => "recharge",
            CantReason::Attract => "attract",
        };
        self.lines.push(format!("|cant|{ident}|{tag}"));
    }

    fn on_type_eff(&mut self, target_side: usize, type_mod: i8, is_immune: bool) {
        let ident = self.active_ident(target_side);
        if is_immune {
            self.lines.push(format!("|-immune|{ident}"));
        } else if type_mod > 0 {
            self.lines.push(format!("|-supereffective|{ident}"));
        } else if type_mod < 0 {
            self.lines.push(format!("|-resisted|{ident}"));
        }
    }

    fn on_miss(&mut self, att_side: usize) {
        let ident = self.active_ident(att_side);
        self.lines.push(format!("|-miss|{ident}"));
    }

    fn on_fail(&mut self, att_side: usize) {
        let ident = self.active_ident(att_side);
        self.lines.push(format!("|-fail|{ident}"));
    }

    fn on_protect(&mut self, def_side: usize) {
        let ident = self.active_ident(def_side);
        self.lines.push(format!("|-activate|{ident}|Protect"));
    }

    fn on_sub_hit(&mut self, def_side: usize, is_crit: bool, broke: bool) {
        let ident = self.active_ident(def_side);
        if is_crit {
            self.lines.push(format!("|-crit|{ident}"));
        }
        self.lines.push(format!("|-activate|{ident}|Substitute"));
        if broke {
            self.lines.push(format!("|-end|{ident}|Substitute"));
        }
    }

    fn on_direct_hit(&mut self, target_side: usize, new_hp: u16, is_crit: bool) {
        let ident = self.active_ident(target_side);
        if is_crit {
            self.lines.push(format!("|-crit|{ident}"));
        }
        let cond = self.active_cond(target_side, new_hp);
        self.lines.push(format!("|-damage|{ident}|{cond}"));
    }

    fn on_indirect_damage(
        &mut self,
        target_side: usize,
        new_hp: u16,
        source: IndirectDmgSource,
    ) {
        let ident = self.active_ident(target_side);
        let cond = self.active_cond(target_side, new_hp);
        let from = match source {
            IndirectDmgSource::Spikes => "Spikes",
            IndirectDmgSource::Brn => "brn",
            IndirectDmgSource::Psn | IndirectDmgSource::Tox => "psn",
            IndirectDmgSource::LeechSeed => "Leech Seed",
            IndirectDmgSource::Nightmare => "Nightmare",
            IndirectDmgSource::Curse | IndirectDmgSource::CurseGhost => "Curse",
            IndirectDmgSource::Sandstorm => "Sandstorm",
            IndirectDmgSource::Recoil => "Recoil",
            IndirectDmgSource::Crash => "highjumpkick",
            IndirectDmgSource::Substitute => "move: Substitute",
            IndirectDmgSource::BellyDrum => "move: Belly Drum",
            IndirectDmgSource::Confusion => "confusion",
            IndirectDmgSource::DestinyBond => "move: Destiny Bond",
        };
        self.lines
            .push(format!("|-damage|{ident}|{cond}|[from] {from}"));
    }

    fn on_heal(&mut self, side: usize, new_hp: u16, source: HealSource, src_id: u8) {
        let ident = self.active_ident(side);
        let cond = self.active_cond(side, new_hp);
        match source {
            HealSource::Leftovers => {
                self.lines
                    .push(format!("|-heal|{ident}|{cond}|[from] item: leftovers"));
            }
            HealSource::Item => {
                let it_name = ITEM_KEYS.get(src_id as usize).copied().unwrap_or("");
                self.lines
                    .push(format!("|-heal|{ident}|{cond}|[from] item: {it_name}"));
            }
            HealSource::Rest => {
                self.lines
                    .push(format!("|-heal|{ident}|{cond}|[from] move: Rest"));
            }
            HealSource::LeechSeed => {
                self.lines
                    .push(format!("|-heal|{ident}|{cond}|[from] Leech Seed"));
            }
            HealSource::Drain => {
                self.lines
                    .push(format!("|-heal|{ident}|{cond}|[from] drain"));
            }
            HealSource::Move | HealSource::Present => {
                self.lines.push(format!("|-heal|{ident}|{cond}"));
            }
        }
    }

    fn on_sethp(&mut self, side: usize, new_hp: u16) {
        let ident = self.active_ident(side);
        let cond = self.active_cond(side, new_hp);
        self.lines.push(format!("|-sethp|{ident}|{cond}"));
    }

    fn on_status(&mut self, target_side: usize, status: u8) {
        let s = target_side & 1;
        let sl = self.active[s];
        let st = Status::from_u8(status);
        self.cur_status[s][sl] = st;
        let code = status_code(st);
        if !code.is_empty() {
            let ident = self.active_ident(s);
            self.lines.push(format!("|-status|{ident}|{code}"));
        }
    }

    fn on_status_rest(&mut self, target_side: usize) {
        let s = target_side & 1;
        let sl = self.active[s];
        self.cur_status[s][sl] = Status::Slp;
        let ident = self.active_ident(s);
        self.lines
            .push(format!("|-status|{ident}|slp|[from] move: Rest"));
    }

    fn on_cure_status(&mut self, side: usize, old_status: u8) {
        let s = side & 1;
        let sl = self.active[s];
        self.cur_status[s][sl] = Status::None;
        let code = status_code(Status::from_u8(old_status));
        if !code.is_empty() {
            let ident = self.active_ident(s);
            self.lines.push(format!("|-curestatus|{ident}|{code}"));
        }
    }

    fn on_cure_team(&mut self, side: usize) {
        let s = side & 1;
        for sl in 0..3 {
            if self.cur_status[s][sl] != Status::Fnt {
                self.cur_status[s][sl] = Status::None;
            }
        }
        let ident = self.active_ident(s);
        self.lines.push(format!("|-cureteam|{ident}"));
    }

    fn on_boost(&mut self, side: usize, stat: u8, delta: i8) {
        if delta == 0 {
            return;
        }
        let ident = self.active_ident(side);
        let sk = stat_key(stat);
        if delta > 0 {
            self.lines.push(format!("|-boost|{ident}|{sk}|{delta}"));
        } else {
            let mag = delta.unsigned_abs();
            self.lines.push(format!("|-unboost|{ident}|{sk}|{mag}"));
        }
    }

    fn on_set_boost(&mut self, side: usize, stat: u8, val: i8) {
        let ident = self.active_ident(side);
        let sk = stat_key(stat);
        self.lines.push(format!("|-setboost|{ident}|{sk}|{val}"));
    }

    fn on_copy_boost(&mut self, dst: usize, src: usize) {
        let d_ident = self.active_ident(dst);
        let s_ident = self.active_ident(src);
        self.lines.push(format!("|-copyboost|{d_ident}|{s_ident}"));
    }

    fn on_clear_all_boost(&mut self) {
        self.lines.push("|-clearallboost".to_string());
    }

    fn on_start_vol(&mut self, side: usize, vol: PubVol) {
        let ident = self.active_ident(side);
        if vol == PubVol::Trapped {
            self.lines.push(format!("|-activate|{ident}|trapped"));
        } else {
            self.lines
                .push(format!("|-start|{ident}|{}", pub_vol_name(vol)));
        }
    }

    fn on_end_vol(&mut self, side: usize, vol: PubVol) {
        let ident = self.active_ident(side);
        self.lines
            .push(format!("|-end|{ident}|{}", pub_vol_name(vol)));
    }

    fn on_side_cond(&mut self, side: usize, cond: PubSideCond, active: bool) {
        let s = (side & 1) + 1;
        let name = side_cond_name(cond);
        if active {
            self.lines.push(format!("|-sidestart|p{s}|{name}"));
        } else {
            self.lines.push(format!("|-sideend|p{s}|{name}"));
        }
    }

    fn on_weather(&mut self, weather: u8) {
        let tag = match Weather::from_u8(weather) {
            Weather::Sun => "SunnyDay",
            Weather::Rain => "RainDance",
            Weather::Sandstorm => "Sandstorm",
            Weather::None => "none",
        };
        self.lines.push(format!("|-weather|{tag}"));
    }

    fn on_single_move(&mut self, side: usize, is_dbond: bool) {
        if is_dbond {
            let ident = self.active_ident(side);
            self.lines.push(format!("|-singlemove|{ident}|Destiny Bond"));
        }
    }

    fn on_single_turn(&mut self, side: usize, is_protect: bool) {
        let ident = self.active_ident(side);
        let name = if is_protect { "Protect" } else { "Endure" };
        self.lines.push(format!("|-singleturn|{ident}|{name}"));
    }

    fn on_end_item(&mut self, side: usize, item_id: u8) {
        if item_id == ITEM_NONE {
            return;
        }
        let ident = self.active_ident(side);
        let it_name = ITEM_KEYS.get(item_id as usize).copied().unwrap_or("");
        self.lines.push(format!("|-enditem|{ident}|{it_name}"));
    }

    fn on_activate_item(&mut self, side: usize, item_id: u8) {
        if item_id == ITEM_NONE {
            return;
        }
        let ident = self.active_ident(side);
        let it_name = ITEM_KEYS.get(item_id as usize).copied().unwrap_or("");
        self.lines
            .push(format!("|-activate|{ident}|item: {it_name}"));
    }

    fn on_thief(&mut self, thief_side: usize, victim_side: usize, item_id: u8) {
        if item_id == ITEM_NONE {
            return;
        }
        let t_ident = self.active_ident(thief_side);
        let v_ident = self.active_ident(victim_side);
        let it_name = ITEM_KEYS.get(item_id as usize).copied().unwrap_or("");
        self.lines.push(format!(
            "|-item|{t_ident}|{it_name}|[from] move: Thief|[of] {v_ident}"
        ));
    }

    fn on_spite(&mut self, target_side: usize, move_id: u8, cut: u8) {
        let ident = self.active_ident(target_side);
        let mname = MOVE_KEYS.get(move_id as usize).copied().unwrap_or("");
        self.lines
            .push(format!("|-activate|{ident}|move: Spite|{mname}|{cut}"));
    }

    fn on_faint(&mut self, side: usize, slot: usize) {
        let s = side & 1;
        self.cur_status[s][slot] = Status::Fnt;
        let ident = self.slot_ident(s, slot);
        self.lines.push(format!("|faint|{ident}"));
    }

    fn on_upkeep(&mut self) {
        self.lines.push("|upkeep".to_string());
    }

    fn on_turn(&mut self, turn: u16) {
        self.lines.push(format!("|turn|{turn}"));
    }

    fn on_winner(&mut self, winner: Winner) {
        match winner {
            Winner::P1 => self.lines.push("|win|p1".to_string()),
            Winner::P2 => self.lines.push("|win|p2".to_string()),
            Winner::Tie => self.lines.push("|tie".to_string()),
            Winner::Ongoing => {}
        }
    }
}

/// Initialize a 6-pick-3 Castle battle and synchronize both POV [`Observer`]s through the
/// exact public protocol stream (including Turn-0 Berserk Gene lead entry triggers).
pub fn init_battle_with_observers<R: BattleRng>(
    rosters: &[[MonStatic; 6]; 2],
    picks: &[[usize; 3]; 2],
    rng: &mut R,
    cfg: ObserverConfig,
) -> (BattleState, BattleStatic, [Observer; 2]) {
    let info = BattleStatic::from_rosters(&rosters[0], picks[0], &rosters[1], picks[1]);
    let mut obs = [Observer::with_config(0, cfg), Observer::with_config(1, cfg)];

    // Announce 6-mon preview rosters publicly.
    for side in 0..2 {
        for m in &rosters[side] {
            let it = if m.item != ITEM_NONE { "|item" } else { "" };
            let line = format!("|poke|p{}|{}{it}", side + 1, format_mon_details(m));
            obs[0].push_line(&line);
            obs[1].push_line(&line);
        }
        // Populate each side's own exact private stats & items (strictly POV-symmetric).
        obs[side].ingest_own_roster(&rosters[side]);
    }

    // Lead switches at full HP.
    for side in 0..2 {
        let m = info.mon(side, 0);
        let sp = SPECIES_KEYS
            .get(m.species as usize)
            .copied()
            .unwrap_or("missingno");
        let line = format!(
            "|switch|p{}a: {sp}|{}|{}/{}",
            side + 1,
            format_mon_details(m),
            m.max_hp(),
            m.max_hp()
        );
        obs[0].push_line(&line);
        obs[1].push_line(&line);
    }

    // Initialize state with Turn-0 entry events (Berserk Gene) emitted before `|turn|1`.
    let pre = BattleState::new(&info);
    let mut emitter = ProtocolEmitter::new(&pre, &info);
    let st = init_battle_obs(&info, rng, &mut emitter);
    for line in emitter.lines() {
        obs[0].push_line(line);
        obs[1].push_line(line);
    }
    obs[0].push_line("|turn|1");
    obs[1].push_line("|turn|1");

    (st, info, obs)
}

/// Advance the 64B battle state by one step and feed the exact canonical public protocol lines
/// to both POV [`Observer`]s.
pub fn step_with_observers<R: BattleRng>(
    state: &mut BattleState,
    info: &BattleStatic,
    actions: [Action; 2],
    rng: &mut R,
    obs: &mut [Observer; 2],
) -> Vec<String> {
    let mut emitter = ProtocolEmitter::new(state, info);
    step(state, info, actions, rng, &mut emitter);
    let lines = emitter.into_lines();
    for line in &lines {
        obs[0].push_line(line);
        obs[1].push_line(line);
    }
    lines
}
