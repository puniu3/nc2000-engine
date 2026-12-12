//! Replay generator for the offline move non-use experiment.
//! One barn task per ID. Arguments: ID OUTPUT [probe]. The output contains
//! lossless NC2 trajectories and can be re-scored without repeating search.
use nc2000_bot::{
    preview::{MetaPool, MetaTeam},
    Agent, BlindAgent, RandomAgent, RmConfig, SplitMix64,
};
use nc2000_engine::{
    battle::SearchChoice,
    dex::{toid, Dex},
    replay::Replay,
};
use serde_json::json;
use std::sync::Arc;

mod probe;

const ITERS: u32 = 3000;

// Neither rerolling moves nor reordering the preview can change the partition.
fn fold(team: &MetaTeam) -> u64 {
    let mut species: Vec<_> = team.sets.iter().map(|p| toid(&p.species)).collect();
    species.sort();
    species
        .join(",")
        .bytes()
        .fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        })
        % 5
}

fn play(
    dex: &Dex,
    prior: &Arc<MetaPool>,
    mut replay: Replay,
    mut rng: SplitMix64,
    random: bool,
) -> String {
    let mut battle = replay.initial(dex).unwrap();
    let mut bots: [Box<dyn Agent>; 2] = std::array::from_fn(|_| -> Box<dyn Agent> {
        if random {
            Box::new(RandomAgent::new(rng.next()))
        } else {
            Box::new(BlindAgent::new(
                RmConfig {
                    iterations: ITERS,
                    c: 0.4,
                    ..Default::default()
                },
                prior.clone(),
                rng.next(),
            ))
        }
    });
    while battle.outcome().is_none() && battle.turn <= 80 {
        let picks = std::array::from_fn(|s| {
            let legal = battle.legal_choices(dex, s);
            match legal.first()? {
                SearchChoice::Team(_) => Some(legal[rng.below(legal.len())]),
                _ => Some(bots[s].choose(&battle, dex, s, &legal)),
            }
        });
        assert_ne!(picks, [None; 2]);
        battle.apply_choices(dex, picks).unwrap();
        replay.rounds.push(picks);
    }
    replay.encode(dex).unwrap()
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        args.len() == 3 || (args.len() == 4 && args[3] == "probe"),
        "expected ID OUTPUT [probe]"
    );
    let id: u64 = args[1].parse().unwrap();
    let dex = Dex::from_json(include_str!("../../../../data/gen2stadium2.json")).unwrap();
    let pool: MetaPool = serde_json::from_str(include_str!(
        "../../../../data/belief-pool-v3/belief-pool.json"
    ))
    .unwrap();
    let prior = Arc::new(MetaPool {
        teams: pool.teams.iter().filter(|t| fold(t) < 2).cloned().collect(),
    });
    if args.len() == 4 {
        probe::run(id, &args[2], &dex, &pool, &prior);
        return;
    }
    let dev = id % 3 == 0;
    let teams: Vec<_> = pool
        .teams
        .iter()
        .filter(|t| if dev { fold(t) == 2 } else { fold(t) >= 3 })
        .collect();
    let mut rng = SplitMix64::new(0x245b_a67a_0000_0000 ^ id);
    let t = std::array::from_fn::<_, 2, _>(|_| teams[rng.below(teams.len())]);
    let replay = Replay {
        teams: t.map(|team| team.sets.clone()),
        seed: rng.battle_seed(),
        caps: [Some(155); 2],
        open: false,
        bot_side: 0,
        ruleset: Default::default(),
        rounds: vec![],
    };
    let blind = play(&dex, &prior, replay.clone(), rng.clone(), false);
    let random = play(&dex, &prior, replay, rng, true);
    let result = json!({
        "id": id, "dev": dev, "teams": t.map(|team| &team.id),
        "iterations": ITERS, "blind": blind, "random": random
    });
    std::fs::write(&args[2], result.to_string()).unwrap();
    println!("{}", json!({"id":id,"games":2}));
}
