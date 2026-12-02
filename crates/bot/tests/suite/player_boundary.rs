//! Product boundary regressions use the independent player frame as oracle.
use conformance::fixture::repo_root;
use nc2000_bot::{
    import::announce_hp,
    player::PlayerChannel,
    player_state::LocalPlayer,
    preview::{load_meta_pool, MetaPool, MetaTeam},
    smmcts::SelRule,
};
use nc2000_bot::{
    Agent, Belief, BlindAgent, BlindSearch, ProtocolAgent, RmConfig,
    SplitMix64,
};
use nc2000_engine::{
    battle::PokemonSet,
    state::{Battle, Status, DK},
};
use serde_json::json;
use std::sync::Arc;

fn config() -> RmConfig {
    RmConfig {
        iterations: std::env::var("NC2000_BOUNDARY_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(512),
        c: 0.4,
        rule: SelRule::Ucb,
        ..Default::default()
    }
}

#[test]
fn product_search_ignores_real_hp_counters_moves_and_battle_rng_on_both_sides() {
    let dex = super::common::dex();
    let pool = load_meta_pool(&repo_root().join("data/belief-pool-v3/belief-pool.json"));
    let catalog = load_meta_pool(&repo_root().join("data/team-pool-v2/team-pool.json"));
    for side in 0..2 {
        let own = &catalog.teams[0].sets;
        let foe = &pool.teams[0].sets;
        let teams = if side == 0 { [own, foe] } else { [foe, own] };
        let base = Battle::from_fixture(&dex, "1,2,3,4", teams[0], teams[1]).unwrap();
        let mut agents =
            [0, 1].map(|_| BlindAgent::new(config(), Arc::new(pool.clone()), 97));
        let mut roots = [base.clone(), base];
        for (i, b) in roots.iter_mut().enumerate() {
            let cs = b.legal_choices(&dex, side);
            agents[i].choose(b, &dex, side, &cs); // Capture only the submitted own set at preview.
            for player in 0..2 {
                b.choose(
                    &dex,
                    player,
                    if player != side && i == 1 {
                        "team 1,4,5"
                    } else {
                        "team 1,2,3"
                    },
                )
                .unwrap();
            }
            let mine = b.active_id(side).unwrap();
            b.restore_status(&dex, mine, Status::Slp, b.active_id(1 - side));
            b.poke_mut(mine)
                .status_state
                .set_int(DK::Time, if i == 0 { 1 } else { 3 });
            let subject = format!("p{}a: {}", side + 1, b.poke(mine).name.as_str());
            b.add(&["-status", &subject, "slp"]);
            let target = b.active_id(1 - side).unwrap();
            assert_eq!(b.poke(target).maxhp, 166);
            b.poke_mut(target).hp = 164 + i as i32;
            // Unused move identity, hidden current speed and upcoming chance
            // are all absent from the player frame.
            if i == 1 {
                let splash = dex.moves.id("splash").unwrap();
                b.poke_mut(target).base_move_slots[0].id = splash;
                b.poke_mut(target).move_slots[0].id = splash;
                b.poke_mut(target).stored_stats[4] = 1;
                b.poke_mut(target).item = dex.items.id("quickclaw");
            }
            let subject = format!("p{}a: {}", 2 - side, b.poke(target).name.as_str());
            let (secret, shared) = b.get_health(target);
            b.add_split(
                if side == 0 { "p2" } else { "p1" },
                &["-damage", &subject, &secret],
                &["-damage", &subject, &shared],
            );
            b.set_quick_claw_roll(i == 1);
            b.reseed(100 + i as u64);
            // The other player's unannounced pending input is not knowledge.
            let pending = b.legal_choices(&dex, 1 - side);
            b.choose(&dex, 1 - side, &pending[i % pending.len()].to_input(&dex))
                .unwrap();
        }
        let frames = roots.each_ref().map(|b| {
            PlayerChannel::new(side)
                .frame(&mut b.clone(), &dex)
                .unwrap()
        });
        assert_eq!(frames[0], frames[1]);
        let mut models = Vec::new();
        let mut values = Vec::new();
        let mut picks = Vec::new();
        for (i, b) in roots.iter_mut().enumerate() {
            let (local, obs) = LocalPlayer::new(b, &dex, side).unwrap();
            let mut belief = Belief::new(&dex, &pool, &obs);
            belief.sync(&dex, &obs);
            let position = local
                .position(&dex, &mut belief, &obs, &mut SplitMix64::new(17))
                .unwrap();
            models.push(format!("{:?}", position.model()));
            let mut search = BlindSearch::from_observation(&position, &dex, config(), side, 97);
            search.step(&dex, &belief, &obs, config().iterations);
            values.push((
                search.visits().to_vec(),
                search.means(),
                search.dominated().to_vec(),
                search.best(),
            ));
            let cs = b.legal_choices(&dex, side);
            picks.push(agents[i].choose(b, &dex, side, &cs));
        }
        assert_eq!(models[0], models[1]);
        assert_eq!(values[0], values[1]);
        assert_eq!(picks[0], picks[1]);
    }
}

fn mon(species: &str, item: &str, speed: u16, hp: u16) -> PokemonSet {
    serde_json::from_value(
        json!({"name":species,"species":species,"level":50,"gender":"M","item":item,
        "moves":if species=="Starmie" {vec!["Recover","Surf"]} else {vec!["Body Slam"]},
        "ivs":{"hp":30,"atk":30,"def":30,"spa":30,"spd":30,"spe":30},
        "evs":{"hp":hp,"atk":255,"def":255,"spa":255,"spd":255,"spe":speed}}),
    )
    .unwrap()
}

#[test]
fn protocol_never_excludes_recover_on_one_guessed_item_or_speed() {
    let dex = super::common::dex();
    for (own, candidates) in [
        (
            mon("Starmie", "", 255, 255),
            [
                mon("Snorlax", "Leftovers", 255, 255),
                mon("Snorlax", "Quick Claw", 255, 255),
            ],
        ),
        (
            mon("Starmie", "", 128, 255),
            [
                mon("Starmie", "Leftovers", 0, 255),
                mon("Starmie", "Leftovers", 255, 255),
            ],
        ),
    ] {
        let mut b = Battle::from_fixture(&dex, "1,2,3,4", &[own.clone()], &[candidates[0].clone()])
            .unwrap();
        b.choose(&dex, 0, "team 1").unwrap();
        b.choose(&dex, 1, "team 1").unwrap();
        let f = PlayerChannel::new(0).frame(&mut b, &dex).unwrap();
        for reverse in [false, true] {
            let mut pool = MetaPool {
                teams: candidates
                    .iter()
                    .enumerate()
                    .map(|(i, s)| MetaTeam {
                        id: i.to_string(),
                        sets: vec![s.clone()],
                        weight: Some(1.),
                    })
                    .collect(),
            };
            if reverse {
                pool.teams.reverse();
            }
            let mut agent = ProtocolAgent::new(&dex, 0, pool, config(), 97);
            agent.set_own_team(vec![own.clone()]);
            for l in &f.lines {
                agent.push_line(&dex, l);
            }
            agent.on_request(&dex, &f.request.to_string()).unwrap();
            assert_eq!(agent.belief().unwrap().candidate_count(), 2);
            assert_eq!(agent.search().unwrap().dominated(), [false, false]);
        }
    }
}

#[test]
fn every_protocol_candidate_reannounces_the_original_hp_bucket() {
    let dex = super::common::dex();
    let own = mon("Starmie", "", 255, 255);
    let candidates = [
        mon("Snorlax", "Leftovers", 255, 255),
        mon("Snorlax", "Leftovers", 255, 0),
    ];
    let pool = MetaPool {
        teams: candidates
            .iter()
            .enumerate()
            .map(|(i, s)| MetaTeam {
                id: i.to_string(),
                sets: vec![s.clone()],
                weight: Some(1.),
            })
            .collect(),
    };
    for den in [48, 100] {
        for cur in [0, 1, den / 2, den - 1, den] {
            let mut b =
                Battle::from_fixture(&dex, "1,2,3,4", &[own.clone()], &[candidates[0].clone()])
                    .unwrap();
            b.choose(&dex, 0, "team 1").unwrap();
            b.choose(&dex, 1, "team 1").unwrap();
            b.add(&["-damage", "p2a: Snorlax", &format!("{cur}/{den}")]);
            let f = PlayerChannel::new(0).frame(&mut b, &dex).unwrap();
            let mut a = ProtocolAgent::new(&dex, 0, pool.clone(), config(), 97);
            a.set_own_team(vec![own.clone()]);
            for l in &f.lines {
                a.push_line(&dex, l);
            }
            a.on_request(&dex, &f.request.to_string()).unwrap();
            let bel = a.belief().unwrap();
            for &pick in bel.alive() {
                let model = bel.determinize_with(
                    &dex,
                    a.battle().unwrap(),
                    a.observer().unwrap(),
                    Some(pick),
                    &mut SplitMix64::new(7),
                );
                let p = model.poke(model.active_id(1).unwrap());
                assert_eq!(
                    announce_hp(p.hp, p.maxhp, den),
                    cur,
                    "{cur}/{den} pick {pick}"
                );
            }
        }
    }
}

#[test]
fn protocol_preserves_public_relaxed_caps_and_unequal_roster_sizes() {
    let dex = super::common::dex();
    let set = |species: &str, level: u8, mov: &str| -> PokemonSet {
        serde_json::from_value(json!({"name":species,"species":species,"level":level,
            "item":"","ability":"","moves":[mov]}))
        .unwrap()
    };
    let teams = [
        vec![set("Mewtwo", 100, "Psychic"); 3],
        vec![set("Magikarp", 1, "Splash")],
    ];
    let mut real = Battle::from_fixture(&dex, "1,2,3,4", &teams[0], &teams[1]).unwrap();
    real.preview_level_caps[0] = None;
    let mut channels = [PlayerChannel::new(0), PlayerChannel::new(1)];
    let mut agents = [0, 1].map(|side| {
        let mut a = ProtocolAgent::new(&dex, side, MetaPool { teams: vec![] }, config(), 97);
        a.set_own_team(teams[side].clone());
        a
    });
    for _ in 0..4 {
        if real.outcome().is_some() {
            break;
        }
        let mut choices = [None, None];
        for side in 0..2 {
            let legal = real.legal_choices(&dex, side);
            if legal.is_empty() {
                continue;
            }
            let frame = channels[side].frame(&mut real, &dex).unwrap();
            for line in frame.lines {
                agents[side].push_line(&dex, &line);
            }
            agents[side]
                .on_request(&dex, &frame.request.to_string())
                .unwrap();
            let model = agents[side].battle().unwrap();
            assert_eq!(model.preview_level_caps, real.preview_level_caps);
            assert_eq!(model.sides[1 - side].roster.len(), teams[1 - side].len());
            let party = &model.sides[side].party;
            assert_eq!(
                party
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                party.len()
            );
            agents[side].step(&dex, 8).unwrap();
            choices[side] = Some(
                nc2000_bot::player::find_choice(&dex, &legal, &agents[side].best(&dex).unwrap())
                    .unwrap(),
            );
        }
        real.apply_choices(&dex, choices).unwrap();
    }
    assert_eq!(real.outcome(), Some(nc2000_engine::battle::Outcome::P1Win));
}

#[test]
fn selecting_self_ko_while_unable_to_move_is_not_a_certain_loss() {
    let dex = super::common::dex();
    let mut own = mon("Golem", "", 255, 255);
    own.moves = vec!["Explosion".into(), "Splash".into()];
    let mut foe = mon("Snorlax", "", 255, 255);
    foe.moves = vec!["Splash".into()];
    let mut real = Battle::from_fixture(&dex, "1,2,3,4", &[own], &[foe]).unwrap();
    real.choose(&dex, 0, "team 1").unwrap();
    real.choose(&dex, 1, "team 1").unwrap();
    let me = real.active_id(0).unwrap();
    let enemy = real.active_id(1).unwrap();
    real.restore_status(&dex, me, Status::Slp, Some(enemy));
    real.poke_mut(me).status_state.set_int(DK::Time, 3);
    real.restore_status(&dex, enemy, Status::Psn, Some(me));
    real.poke_mut(enemy).hp = 1;
    real.add(&["-status", "p1a: Golem", "slp"]);
    real.add(&["-status", "p2a: Snorlax", "psn"]);
    let (secret, shared) = real.get_health(enemy);
    real.add_split(
        "p2",
        &["-damage", "p2a: Snorlax", &secret],
        &["-damage", "p2a: Snorlax", &shared],
    );
    let (local, obs) = LocalPlayer::new(&real, &dex, 0).unwrap();
    let mut belief = Belief::new(&dex, &MetaPool { teams: vec![] }, &obs);
    let position = local
        .position(&dex, &mut belief, &obs, &mut SplitMix64::new(17))
        .unwrap();
    let search = BlindSearch::from_observation(&position, &dex, config(), 0, 97);
    // Independent mechanics oracle: the selected move is never executed;
    // the opponent faints to poison and the user remains alive.
    real.choose(&dex, 0, "move explosion").unwrap();
    real.choose(&dex, 1, "move splash").unwrap();
    assert_eq!(real.outcome(), Some(nc2000_engine::battle::Outcome::P1Win));
    assert!(search.dominated().iter().all(|excluded| !excluded));
}

#[test]
fn protocol_excludes_only_public_certain_noops_without_guessing_foe_state() {
    let dex = super::common::dex();
    let set = |species: &str, moves: &[&str]| -> PokemonSet {
        serde_json::from_value(json!({
            "name": species,
            "species": species,
            "level": 50,
            "moves": moves,
            "happiness": 255
        }))
        .unwrap()
    };

    // 1. Last-mon Perish Song & Destiny Bond are publicly useless on any world.
    let gengar = set("Gengar", &["Ice Punch", "Perish Song", "Destiny Bond"]);
    let snorlax = set("Snorlax", &["Body Slam"]);
    let mut b = Battle::from_fixture(&dex, "1,2,3,4", &[gengar.clone()], &[snorlax.clone()]).unwrap();
    b.choose(&dex, 0, "team 1").unwrap();
    b.choose(&dex, 1, "team 1").unwrap();
    let f = PlayerChannel::new(0).frame(&mut b, &dex).unwrap();
    let pool = MetaPool {
        teams: vec![MetaTeam {
            id: "lax".into(),
            sets: vec![snorlax.clone()],
            weight: Some(1.0),
        }],
    };
    let mut agent = ProtocolAgent::new(&dex, 0, pool.clone(), config(), 97);
    agent.set_own_team(vec![gengar]);
    for line in &f.lines {
        agent.push_line(&dex, line);
    }
    agent.on_request(&dex, &f.request.to_string()).unwrap();
    let (ice_idx, perish_idx, db_idx) = {
        let search = agent.search().unwrap();
        let actions = search.actions();
        let dom = search.dominated();
        let idx = |key: &str| {
            actions
                .iter()
                .position(|c| *c == nc2000_engine::battle::SearchChoice::Move(dex.moves.id(key).unwrap()))
                .unwrap()
        };
        let (ice, perish, db) = (idx("icepunch"), idx("perishsong"), idx("destinybond"));
        assert!(!dom[ice]);
        assert!(dom[perish]);
        assert!(dom[db]);
        (ice, perish, db)
    };
    agent.step(&dex, 120).unwrap();
    let search = agent.search().unwrap();
    assert_eq!(search.visits()[perish_idx], 0);
    assert_eq!(search.visits()[db_idx], 0);
    let _ = ice_idx;
    assert_eq!(agent.best(&dex).unwrap(), "move icepunch");

    // 2. Last-mon Baton Pass and empty-bench Roar are likewise publicly useless.
    let jolteon = set("Jolteon", &["Thunderbolt", "Baton Pass", "Roar"]);
    let mut b2 = Battle::from_fixture(&dex, "1,2,3,4", &[jolteon.clone()], &[snorlax.clone()]).unwrap();
    b2.choose(&dex, 0, "team 1").unwrap();
    b2.choose(&dex, 1, "team 1").unwrap();
    let f2 = PlayerChannel::new(0).frame(&mut b2, &dex).unwrap();
    let mut a2 = ProtocolAgent::new(&dex, 0, pool, config(), 97);
    a2.set_own_team(vec![jolteon]);
    for line in &f2.lines {
        a2.push_line(&dex, line);
    }
    a2.on_request(&dex, &f2.request.to_string()).unwrap();
    let s2 = a2.search().unwrap();
    let actions2 = s2.actions();
    let dom2 = s2.dominated();
    let idx2 = |key: &str| {
        actions2
            .iter()
            .position(|c| *c == nc2000_engine::battle::SearchChoice::Move(dex.moves.id(key).unwrap()))
            .unwrap()
    };
    assert!(!dom2[idx2("thunderbolt")]);
    assert!(dom2[idx2("batonpass")]);
    assert!(dom2[idx2("roar")]);

    // 3. Foe Safeguard publicly masks status and non-Swagger confusion while keeping
    //    Swagger and damaging moves unmasked (even with a switchable foe bench).
    let zapdos = set("Zapdos", &["Thunderbolt", "Thunder Wave", "Confuse Ray", "Swagger"]);
    let blissey = set("Blissey", &["Safeguard", "Splash"]);
    let mut b3 = Battle::from_fixture(
        &dex,
        "1,2,3,4",
        &[zapdos.clone(), snorlax.clone()],
        &[blissey.clone(), snorlax.clone()],
    )
    .unwrap();
    b3.choose(&dex, 0, "team 1,2").unwrap();
    b3.choose(&dex, 1, "team 1,2").unwrap();
    let mut ch3 = PlayerChannel::new(0);
    let f3_init = ch3.frame(&mut b3, &dex).unwrap();
    b3.choose(&dex, 0, "move thunderbolt").unwrap();
    b3.choose(&dex, 1, "move safeguard").unwrap();
    let f3 = ch3.frame(&mut b3, &dex).unwrap();
    let pool3 = MetaPool {
        teams: vec![MetaTeam {
            id: "bliss".into(),
            sets: vec![blissey, snorlax.clone()],
            weight: Some(1.0),
        }],
    };
    let mut a3 = ProtocolAgent::new(&dex, 0, pool3, config(), 97);
    a3.set_own_team(vec![zapdos, snorlax.clone()]);
    for line in f3_init.lines.iter().chain(&f3.lines) {
        a3.push_line(&dex, line);
    }
    a3.on_request(&dex, &f3.request.to_string()).unwrap();
    let s3 = a3.search().unwrap();
    let actions3 = s3.actions();
    let dom3 = s3.dominated();
    let idx3 = |key: &str| {
        actions3
            .iter()
            .position(|c| *c == nc2000_engine::battle::SearchChoice::Move(dex.moves.id(key).unwrap()))
            .unwrap()
    };
    assert!(!dom3[idx3("thunderbolt")]);
    assert!(dom3[idx3("thunderwave")]);
    assert!(dom3[idx3("confuseray")]);
    assert!(!dom3[idx3("swagger")]);

    // 4. Revealed all-Ghost foe trio publicly masks Body Slam, whereas an unrevealed
    //    6-mon roster containing a non-Ghost keeps Body Slam unmasked.
    let lax_atk = set("Snorlax", &["Body Slam", "Earthquake"]);
    let nidoking = set("Nidoking", &["Earthquake"]);
    let misdreavus = set("Misdreavus", &["Shadow Ball"]);
    let gengar_foe = set("Gengar", &["Night Shade"]);
    let haunter = set("Haunter", &["Night Shade"]);
    let exeggutor = set("Exeggutor", &["Psychic"]);
    let foe_roster = vec![
        misdreavus,
        gengar_foe,
        haunter,
        snorlax.clone(),
        exeggutor,
        nidoking.clone(),
    ];
    let mut b4 = Battle::from_fixture(
        &dex,
        "1,2,3,4",
        &[lax_atk.clone(), nidoking.clone()],
        &foe_roster,
    )
    .unwrap();
    b4.choose(&dex, 0, "team 1,2").unwrap();
    b4.choose(&dex, 1, "team 1,2,3").unwrap();
    let mut ch4 = PlayerChannel::new(0);
    let f4_unrevealed = ch4.frame(&mut b4, &dex).unwrap();
    let pool4 = MetaPool {
        teams: vec![MetaTeam {
            id: "ghosts6".into(),
            sets: foe_roster,
            weight: Some(1.0),
        }],
    };
    let mut a4 = ProtocolAgent::new(&dex, 0, pool4, config(), 97);
    a4.set_own_team(vec![lax_atk, nidoking]);
    for line in &f4_unrevealed.lines {
        a4.push_line(&dex, line);
    }
    a4.on_request(&dex, &f4_unrevealed.request.to_string()).unwrap();
    {
        let s4 = a4.search().unwrap();
        let bs_idx = s4
            .actions()
            .iter()
            .position(|c| *c == nc2000_engine::battle::SearchChoice::Move(dex.moves.id("bodyslam").unwrap()))
            .unwrap();
        assert!(
            !s4.dominated()[bs_idx],
            "unrevealed picks in 6-mon roster keep Body Slam unmasked"
        );
    }
    // Reveal the remaining two Ghost picks via switches.
    b4.choose(&dex, 0, "switch 2").unwrap();
    b4.choose(&dex, 1, "switch 2").unwrap();
    let f4_mid = ch4.frame(&mut b4, &dex).unwrap();
    for line in &f4_mid.lines {
        a4.push_line(&dex, line);
    }
    b4.choose(&dex, 0, "switch 2").unwrap();
    b4.choose(&dex, 1, "switch 3").unwrap();
    let f4_revealed = ch4.frame(&mut b4, &dex).unwrap();
    for line in &f4_revealed.lines {
        a4.push_line(&dex, line);
    }
    a4.on_request(&dex, &f4_revealed.request.to_string()).unwrap();
    {
        let s4 = a4.search().unwrap();
        let idx4 = |key: &str| {
            s4.actions()
                .iter()
                .position(|c| *c == nc2000_engine::battle::SearchChoice::Move(dex.moves.id(key).unwrap()))
                .unwrap()
        };
        assert!(
            s4.dominated()[idx4("bodyslam")],
            "all 3 picks revealed as Ghosts publicly masks Body Slam"
        );
        assert!(!s4.dominated()[idx4("earthquake")]);
    }

    // 5. Poisoned foe (residual_damage_wait) unmasks last-mon Perish Song for stall turns.
    let gengar_tox = set("Gengar", &["Ice Punch", "Perish Song", "Toxic"]);
    let foe_splash = set("Snorlax", &["Splash"]);
    let mut b5 = Battle::from_fixture(
        &dex,
        "1,2,3,4",
        &[gengar_tox.clone()],
        &[foe_splash.clone()],
    )
    .unwrap();
    b5.choose(&dex, 0, "team 1").unwrap();
    b5.choose(&dex, 1, "team 1").unwrap();
    let mut ch5 = PlayerChannel::new(0);
    let f5_init = ch5.frame(&mut b5, &dex).unwrap();
    b5.choose(&dex, 0, "move toxic").unwrap();
    b5.choose(&dex, 1, "move splash").unwrap();
    let f5 = ch5.frame(&mut b5, &dex).unwrap();
    let pool5 = MetaPool {
        teams: vec![MetaTeam {
            id: "lax5".into(),
            sets: vec![foe_splash],
            weight: Some(1.0),
        }],
    };
    let mut a5 = ProtocolAgent::new(&dex, 0, pool5, config(), 97);
    a5.set_own_team(vec![gengar_tox]);
    for line in f5_init.lines.iter().chain(&f5.lines) {
        a5.push_line(&dex, line);
    }
    a5.on_request(&dex, &f5.request.to_string()).unwrap();
    let s5 = a5.search().unwrap();
    let perish5 = s5
        .actions()
        .iter()
        .position(|c| *c == nc2000_engine::battle::SearchChoice::Move(dex.moves.id("perishsong").unwrap()))
        .unwrap();
    assert!(
        !s5.dominated()[perish5],
        "poisoned foe (residual_damage_wait) unmasks last-mon Perish Song"
    );
}

