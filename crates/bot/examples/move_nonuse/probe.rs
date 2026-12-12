//! Matched first-turn interventions. Only the second move changes.
use super::*;
use nc2000_bot::player::{action_input, PlayerChannel};
use nc2000_engine::battle::PokemonSet;

fn lead(
    dex: &Dex,
    replay: &Replay,
    species: [&str; 2],
    rng: &mut SplitMix64,
) -> [Option<SearchChoice>; 2] {
    let mut b = replay.initial(dex).unwrap();
    std::array::from_fn(|s| {
        let choices: Vec<_> = b
            .legal_choices(dex, s)
            .into_iter()
            .filter(|c| match c {
                SearchChoice::Team([first, _, _]) => {
                    replay.teams[s][*first as usize - 1].species == species[s]
                }
                _ => false,
            })
            .collect();
        Some(choices[rng.below(choices.len())])
    })
}

const PROBE_ITERS: u32 = 9000;
pub(super) fn run(id: u64, path: &str, dex: &Dex, pool: &MetaPool, prior: &Arc<MetaPool>) {
    let mut rng = SplitMix64::new(0xf10c_a7ac_0000_0000 ^ id);
    let target = ["Exeggutor", "Venusaur", "Dragonite", "Zapdos", "Snorlax"][id as usize % 5];
    let sample = |rng: &mut SplitMix64, predicate: &dyn Fn(&PokemonSet) -> bool| {
        let teams: Vec<_> = pool
            .teams
            .iter()
            .filter(|t| fold(t) >= 2 && t.sets.iter().any(predicate))
            .collect();
        teams[rng.below(teams.len())]
    };
    let left = sample(&mut rng, &|p| {
        p.species == "Suicune"
            && p.level == 50
            && p.moves == ["Surf", "Ice Beam", "Rest", "Sleep Talk"]
    });
    let right = sample(&mut rng, &|p| p.species == target);
    let mut replay = Replay {
        teams: [left.sets.clone(), right.sets.clone()],
        seed: rng.battle_seed(),
        caps: [Some(155); 2],
        open: false,
        bot_side: 0,
        ruleset: Default::default(),
        rounds: vec![],
    };
    replay
        .rounds
        .push(lead(dex, &replay, ["Suicune", target], &mut rng));
    let seeds = [rng.next(), rng.next()];
    let mut opponent = None;
    let mut arms = json!({});
    for variant in ["Ice Beam", "Toxic", "Roar"] {
        replay.teams[0]
            .iter_mut()
            .find(|m| m.species == "Suicune")
            .unwrap()
            .moves[1] = variant.to_string();
        replay.rounds.truncate(1);
        let mut b = replay.at(dex, 1).unwrap();
        let picks = std::array::from_fn(|s| {
            let mut bot = BlindAgent::new(
                RmConfig {
                    iterations: PROBE_ITERS,
                    c: 0.4,
                    ..Default::default()
                },
                prior.clone(),
                seeds[s],
            );
            let legal = b.legal_choices(dex, s);
            Some(bot.choose(&b, dex, s, &legal))
        });
        assert_eq!(*opponent.get_or_insert(picks[1]), picks[1]);
        b.apply_choices(dex, picks).unwrap();
        replay.rounds.push(picks);
        let lines = PlayerChannel::new(1).frame(&mut b, dex).unwrap().lines;
        let surf = lines
            .iter()
            .any(|l| l.starts_with("|move|p1a: ") && l.split('|').nth(3) == Some("Surf"));
        arms[variant] = json!({
            "choice": action_input(dex, picks[0].unwrap()), "surf": surf,
            "replay": replay.encode(dex).unwrap()
        });
    }
    let result = json!({
        "id": id, "target": target, "teams": [left.id, right.id],
        "iterations": PROBE_ITERS, "arms": arms
    });
    std::fs::write(path, result.to_string()).unwrap();
    println!("{}", json!({"id":id,"arms":3}));
}
