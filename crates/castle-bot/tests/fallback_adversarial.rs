//! Exercise the fallback through the same observation and request boundary as live play.
use gen2_castle_bot::{
    format_condition, format_mon_details, parse_json_mon_set, BeliefDagBot, BeliefPool,
};
use gen2_castle_engine::{
    dex_data::move_from_name, step_noop, Action, BattleState, BattleStatic, Gen5Rng, MonStatic,
    Status,
};
use serde_json::{json, Value};

fn exited() -> BeliefDagBot {
    let mut bot = BeliefDagBot::new(0, 17);
    bot.push_line("|switch|p2a: Alakazam|Alakazam, L50|161/161");
    bot.push_line("|move|p2a: Alakazam|Disable|p1a: lead|[miss]");
    assert!(bot.observer().out_of_scope);
    bot
}

fn fallback(bot: &mut BeliefDagBot, request: &Value, legal: &[String]) -> String {
    let decision = bot.choose(request, legal, true).unwrap();
    let choice = decision.choice.unwrap();
    assert!(legal.contains(&choice));
    assert_eq!((decision.iters, decision.fallbacks), (0, 1));
    choice
}

#[test]
fn wait_and_singleton_preserve_exit_and_skip_search() {
    let mut bot = exited();
    let wait = bot.choose(&json!({"wait":true}), &[], false).unwrap();
    assert_eq!((wait.choice, wait.iters, wait.fallbacks), (None, 0, 0));
    assert!(bot.choose(&Value::Null, &[], true).is_err());
    let only = ["move struggle".to_owned()];
    let forced = bot.choose(&Value::Null, &only, true).unwrap();
    assert_eq!(forced.choice.as_ref(), Some(&only[0]));
    assert_eq!((forced.iters, forced.fallbacks), (0, 0));
    bot.push_line("|turn|2");
    assert!(bot.observer().out_of_scope);
    let legal = ["move Splash", "move Shadow Ball"].map(String::from);
    assert_eq!(fallback(&mut bot, &Value::Null, &legal), legal[1]);
}

#[test]
fn partial_requests_keep_exact_opaque_choices_deterministically() {
    let mut bot = exited();
    for req in [
        Value::Null,
        json!({"side":{"pokemon":[null,{},{"details":"?", "condition":"0/0"}]}}),
        json!({"active":[{"moves":false}], "side":{"pokemon":1}}),
    ] {
        let legal = [
            "move 18446744073709551616",
            "move 0",
            "move 未知",
            "switch ?",
        ]
        .map(String::from);
        let first = fallback(&mut bot, &req, &legal);
        assert_eq!(first, fallback(&mut bot, &req, &legal));
    }
}

#[test]
fn forced_switch_tracks_request_positions_after_reordering() {
    let mut bot = exited();
    let mut req = json!({"forceSwitch":[true],"side":{"pokemon":[
        {"details":"Gengar, L50", "active":true, "condition":"0 fnt"},
        {"details":"Snorlax, L50", "condition":"1/266 frz"},
        {"details":"Machamp, L50", "condition":"196/196"}
    ]}});
    let legal = ["switch 2", "switch 3"].map(String::from);
    assert_eq!(fallback(&mut bot, &req, &legal), legal[1]);
    req["side"]["pokemon"].as_array_mut().unwrap().swap(1, 2);
    assert_eq!(fallback(&mut bot, &req, &legal), legal[0]);
}

#[test]
fn preview_after_unknown_species_counts_the_fallback() {
    let mut bot = BeliefDagBot::new(1, 7);
    bot.push_line("|poke|p1|Unknown, L50");
    assert!(bot.observer().out_of_scope);
    let legal = ["team 123", "team 6, 2, 1"].map(String::from);
    fallback(&mut bot, &json!({"teamPreview":true}), &legal);
}

#[test]
fn incomplete_preview_scores_known_members_and_preserves_the_wire_format() {
    let mut bot = BeliefDagBot::new(0, 11);
    let req = json!({"teamPreview":true, "side":{"pokemon":[
        {"details":"Magikarp, L50", "condition":"126/126","stats":{"spe":131}},
        {"details":"Ditto, L50"}, {"details":"Pikachu, L50"},
        {"details":"Machamp, L50"}, {"details":"Gengar, L50"},
        {"details":"Snorlax, L50", "condition":"266/266","stats":{"spe":81}}
    ]}});
    let legal = ["team 123", "team 6, 2, 3"].map(String::from);
    assert_eq!(fallback(&mut bot, &req, &legal), legal[1]);
    assert!(bot.preview_opp_ev().is_none());
}

#[test]
fn numeric_actions_use_live_move_ids_even_without_private_stats() {
    let mut bot = exited();
    bot.push_line("|switch|p2a: Rhydon|Rhydon, L50|211/211");
    let req = json!({
        "side":{"pokemon":[{"details":"Starmie, L50","active":true,"condition":"166/166",
                            "moves":["thunderbolt","surf"]}]},
        "active":[{"moves":[{"id":"thunderbolt","pp":10},{"id":"surf","pp":10}]}]
    });
    let named = ["move thunderbolt", "move surf"].map(String::from);
    let slots = ["move 1", "move 2"].map(String::from);
    assert_eq!(fallback(&mut bot, &req, &named), named[1]);
    assert_eq!(fallback(&mut bot, &req, &slots), slots[1]);
}

// Replay each offered attack independently in the engine. The opponent's scripted
// move only supplies a witness. The first attack fails even without knowing it.
fn check_hit(
    species: &str,
    moves: [&str; 2],
    status: Status,
    foe: &str,
    reply: &str,
    hp: u16,
    sub: u8,
) {
    let mut learned = moves.to_vec();
    if status == Status::Slp {
        learned.push("rest");
    }
    let own = parse_json_mon_set(&json!({"species":species,"moves":learned})).unwrap();
    let opp = parse_json_mon_set(&json!({"species":foe,"moves":[reply]})).unwrap();
    let empty = MonStatic::default();
    let info = BattleStatic::new([own, empty, empty], [opp, empty, empty]);
    let mut initial = BattleState::new(&info);
    initial.active_mon_mut(0).set_status(status);
    if status == Status::Slp {
        initial.active_mon_mut(0).set_sleep_turns(3);
    }
    initial.active_mon_mut(1).set_hp(hp);
    initial.sub_hp[1] = sub;
    let damage = moves.map(|name| {
        let mut state = initial;
        let mid = move_from_name(name).unwrap();
        let slot = own.moves.iter().position(|&m| m == mid).unwrap();
        step_noop(
            &mut state,
            &info,
            [Action(slot as u8), Action(0)],
            &mut Gen5Rng::new(1),
        );
        if name == "counter" {
            assert!(state.active_mon(0).is_alive() && state.active_mon(0).hp() < own.max_hp());
        }
        hp - state.active_mon(1).hp() + u16::from(sub - state.sub_hp[1])
    });
    assert_eq!(damage[0], 0, "{moves:?}");
    assert!(damage[1] > 0, "{moves:?}");

    let mut bot = exited();
    let details = format_mon_details(&own);
    let condition = format_condition(own.max_hp(), own.max_hp(), status);
    bot.push_line(&format!("|switch|p1a: lead|{details}|{condition}"));
    bot.push_line(&format!(
        "|switch|p2a: foe|{}|{hp}/{}",
        format_mon_details(&opp),
        opp.max_hp()
    ));
    if sub > 0 {
        bot.push_line("|-start|p2a: foe|Substitute");
        assert!(bot.observer().opp().sub_active);
    }
    if status == Status::Slp {
        bot.push_line("|-status|p1a: lead|slp|[from] move: Rest");
        assert!(bot.observer().own().roster[0].is_rest_sleep);
    }
    let req = json!({"side":{"pokemon":[{
        "details":details, "active":true, "condition":condition, "moves":learned,
        "stats":{"atk":own.stat(0),"def":own.stat(1),"spa":own.stat(2),"spd":own.stat(3),"spe":own.stat(4)}
    },{"details":"Ditto, L50","condition":"0 fnt"},{"details":"Pikachu, L50","condition":"0 fnt"}]}});
    let [blocked, hit] = moves.map(|m| format!("move {m}"));
    let mut legal = [blocked, hit.clone()];
    for _ in 0..2 {
        assert_eq!(
            fallback(&mut bot, &req, &legal),
            hit,
            "engine damage {damage:?}"
        );
        legal.reverse();
    }
}

#[test]
fn fresh_rest_requires_a_sleep_usable_attack() {
    check_hit(
        "Snorlax",
        ["bodyslam", "snore"],
        Status::Slp,
        "Smeargle",
        "splash",
        1,
        0,
    );
}

#[test]
fn frozen_attacker_can_thaw_with_flame_wheel() {
    check_hit(
        "Arcanine",
        ["flamethrower", "flamewheel"],
        Status::Frz,
        "Smeargle",
        "splash",
        1,
        0,
    );
}

#[test]
fn false_swipe_cannot_finish_one_hp() {
    check_hit(
        "Scyther",
        ["falseswipe", "wingattack"],
        Status::None,
        "Smeargle",
        "splash",
        1,
        0,
    );
}

#[test]
fn draining_attack_cannot_damage_substitute() {
    check_hit(
        "Venusaur",
        ["gigadrain", "razorleaf"],
        Status::None,
        "Quagsire",
        "amnesia",
        151,
        50,
    );
}

#[test]
fn counter_cannot_hit_a_ghost_even_after_physical_damage() {
    check_hit(
        "Smeargle",
        ["counter", "lick"],
        Status::None,
        "Gengar",
        "sludgebomb",
        166,
        0,
    );
}

#[test]
fn no_voluntary_switch_into_lethal_spikes_for_a_type_advantage() {
    let mut bot = exited();
    bot.push_line("|switch|p1a: lead|Machamp, L50|196/196");
    bot.push_line("|switch|p2a: foe|Jolteon, L50|171/171");
    bot.push_line("|-sidestart|p1: Self|Spikes");
    assert!(bot.observer().own().spikes);
    // Rhydon takes 26 HP on entry, before it can ever use Earthquake.
    let req = json!({"side":{"pokemon":[
        {"details":"Machamp, L50","condition":"196/196","active":true,"moves":["seismictoss"],
         "stats":{"atk":181,"def":131,"spa":116,"spd":136,"spe":106}},
        {"details":"Rhydon, L50","condition":"1/211","moves":["earthquake"],
         "stats":{"atk":181,"def":171,"spa":96,"spd":96,"spe":91}},
        {"details":"Ditto, L50","condition":"0 fnt"}
    ]}});
    let legal = ["move seismictoss", "switch 2"].map(String::from);
    assert_eq!(fallback(&mut bot, &req, &legal), legal[0]);
}

#[test]
fn all_excluded_reveals_on_p1_latch_for_p2_and_bypass_search() {
    for &excluded in gen2_castle_engine::dex_data::EXCLUDED_MOVE_KEYS {
        let mut bot = BeliefDagBot::with_is_duct_configs(
            1,
            101,
            BeliefPool::empty(),
            Default::default(),
            Default::default(),
        );
        bot.push_line("|switch|p1a: foe|Smeargle, L50|161/161");
        bot.push_line(&format!("|move|p1a: foe|{excluded}|p2a: lead"));
        assert!(bot.observer().out_of_scope, "{excluded}");
        bot.push_line("|turn|2");
        let legal = ["move shadowball", "move bodyslam"].map(String::from);
        assert_eq!(
            fallback(&mut bot, &Value::Null, &legal),
            legal[1],
            "{excluded}"
        );
    }
}

#[test]
fn preview_without_solver_is_not_counted_as_a_fallback() {
    let mut bot = BeliefDagBot::new(0, 7);
    bot.set_preview_config(None);
    let legal = ["team 123", "team 6, 2, 1"].map(String::from);
    let d = bot
        .choose(&json!({"teamPreview":true}), &legal, true)
        .unwrap();
    assert!(legal.contains(&d.choice.unwrap()));
    assert_eq!((d.iters, d.fallbacks), (0, 0));
}
