//! Production self-play for leaf_canary. One barn parcel per game.
//! Usage: canary_collect ID OUTPUT {ps-human|ps-v5|castle-v5}.
//! For a targeted validation cohort use ps-leech EXCLUSIONS.json, a JSON
//! array of six-species rosters already used in the initial measurement.
use nc2000_bot::{
    compiled_preview::policy_epoch_for, preview::MetaPool, Agent, BlindAgent, RmConfig, SplitMix64,
};
use nc2000_engine::{
    battle::Outcome,
    dex::{toid, Dex},
    replay::Replay,
    Ruleset,
};
use serde_json::{json, Value};
use std::{collections::HashSet, fs::File, io::Write, sync::Arc};

fn shell(team: &Value) -> Vec<String> {
    let mut species: Vec<_> = team["sets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| toid(p["species"].as_str().unwrap()))
        .collect();
    species.sort();
    species
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        args.len() >= 4,
        "expected ID OUTPUT COHORT [EXCLUSIONS.json]"
    );
    let id: u64 = args[1].parse().unwrap();
    let arm = &args[3];
    let targeted = arm == "ps-leech";
    assert_eq!(args.len(), if targeted { 5 } else { 4 });
    let ruleset = match arm.as_str() {
        "ps-human" | "ps-v5" | "ps-leech" => Ruleset::PsStadium2,
        "castle-v5" => Ruleset::castle_free(),
        _ => panic!("unknown cohort"),
    };
    let dex = Dex::from_json(include_str!("../../../data/gen2stadium2.json")).unwrap();
    let prior_json = include_str!("../../../data/belief-pool-v3/belief-pool.json");
    let prior: Arc<MetaPool> = Arc::new(serde_json::from_str(prior_json).unwrap());
    let catalog: Value =
        serde_json::from_str(include_str!("../../../data/team-pool-v5/team-pool.json")).unwrap();
    let full: Value = serde_json::from_str(prior_json).unwrap();
    let live: Value = serde_json::from_str(include_str!("../../../data/live-search.json")).unwrap();
    let profiles: Value =
        serde_json::from_str(include_str!("../../../data/search-profiles.json")).unwrap();
    let preview = live["unknownPreview"].as_u64().unwrap() as u32;
    let cap = live["battle"]["adaptive"].as_u64().unwrap() as u32;
    let c = profiles["blind"]["c"].as_f64().unwrap();
    let dev = arm == "ps-human";
    let v5 = catalog["teams"].as_array().unwrap();
    let mut reserved: HashSet<_> = v5.iter().map(shell).collect();
    if targeted {
        let used: Vec<Vec<String>> =
            serde_json::from_slice(&std::fs::read(&args[4]).unwrap()).unwrap();
        for roster in used {
            let mut ids: Vec<_> = roster.iter().map(|s| toid(s)).collect();
            ids.sort();
            reserved.insert(ids);
        }
    }
    let pool: Vec<_> = if dev || targeted {
        full["teams"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|t| t["provenance"]["origin"] == "human" && !reserved.contains(&shell(t)))
            .filter(|t| {
                !targeted
                    || t["sets"].as_array().unwrap().iter().any(|p| {
                        p["moves"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|m| toid(m.as_str().unwrap()) == "leechseed")
                    })
            })
            .map(|t| (t, 1.))
            .collect()
    } else {
        v5.iter()
            .map(|t| (t, t["drawWeight"].as_f64().unwrap()))
            .collect()
    };
    assert!(!pool.is_empty(), "empty team pool after roster exclusions");
    let mut rng = SplitMix64::new(0x4c44_d897_c728_d5cf ^ id);
    let teams = [0, 1].map(|_| {
        let mut u = rng.next_f64() * pool.iter().map(|t| t.1).sum::<f64>();
        pool.iter()
            .find(|(_, w)| {
                u -= *w;
                u <= 0.
            })
            .unwrap()
            .0
    });
    let mut replay = Replay {
        teams: teams.map(|t| serde_json::from_value(t["sets"].clone()).unwrap()),
        seed: rng.battle_seed(),
        caps: [Some(155); 2],
        open: false,
        bot_side: 0,
        ruleset,
        rounds: vec![],
    };
    let mut b = replay.initial(&dex).unwrap();
    let seeds = [rng.next(), rng.next()];
    let mut bots = seeds.map(|seed| {
        BlindAgent::new(
            RmConfig {
                iterations: cap,
                c,
                ..Default::default()
            },
            prior.clone(),
            seed,
        )
        .with_preview_iterations(preview)
        .with_adaptive_battle_budget()
    });
    let mut decisions = Vec::new();
    while b.outcome().is_none() && b.turn <= 1000 {
        let mut q = [None; 2];
        let mut n = [0; 2];
        let picks = [0, 1].map(|s| {
            let legal = b.legal_choices(&dex, s);
            if legal.is_empty() {
                return None;
            }
            let choice = bots[s].choose(&b, &dex, s, &legal);
            assert!(legal.contains(&choice));
            n[s] = bots[s].last_decision_iterations();
            q[s] = bots[s].last_decision_value();
            Some(choice)
        });
        assert_ne!(picks, [None; 2]);
        decisions.push(json!({"turn":b.turn,"q":q,"n":n}));
        b.apply_choices(&dex, picks).unwrap();
        replay.rounds.push(picks);
    }
    let y = b.outcome().map(|o| match o {
        Outcome::P1Win => 1.,
        Outcome::P2Win => 0.,
        Outcome::Tie => 0.5,
    });
    let code = replay.encode(&dex).unwrap();
    let check = Replay::decode(&dex, &code).unwrap();
    let end = check.at(&dex, check.rounds.len()).unwrap();
    assert_eq!((end.turn, end.outcome()), (b.turn, b.outcome()));
    let raw = json!({"id":id,"dev":dev,"arm":arm,"teams":teams.map(|t|&t["id"]),"shells":teams.map(shell),
        "blind":code,"seeds":seeds,"rules":ruleset.canonical_id(),"epoch":policy_epoch_for(ruleset),
        "preview":preview,"cap":cap,"c":c,"prior_n":prior.teams.len(),"decisions":decisions,"y":y,"turn":b.turn});
    writeln!(File::create_new(&args[2]).unwrap(), "{raw}").unwrap();
    println!("{}", json!({"id":id,"turn":b.turn,"terminal":y.is_some()}));
}
