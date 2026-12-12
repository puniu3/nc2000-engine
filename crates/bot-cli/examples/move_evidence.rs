//! Extract public first-attack evidence from NC2 replays and optional PBS logs.
//! Read paths (one per line) from stdin. Argument 1 is the JSONL output path.
//! Populate labels only after the predictors are frozen.
use castle_wire::{decode_euc_jp, decode_llog, Vocab};
use nc2000_bot::{
    eval::expected_hit_fraction, import::MonSnapshot, player::PlayerChannel, ProtocolTracker,
};
use nc2000_engine::{
    battle::PokemonSet,
    dex::{toid, Accuracy, Dex},
    replay::Replay,
    rules::Ruleset,
    state::{Battle, PokeId, Status},
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufWriter, Write},
};

// Ordinary attacks, excluding sacrifice, recharge, variable HP type, priority,
// two-turn, trapping, fixed-damage, and counter moves.
const MOVES: &str = "
    earthquake icebeam rockslide thunderbolt bodyslam psychic fireblast surf doubleedge
    dynamicpunch drillpeck return thunder crosschop hydropump icepunch megahorn
    razorleaf sludgebomb firepunch bonemerang flamethrower gigadrain thunderpunch
    waterfall shadowball steelwing ancientpower irontail submission strength bubblebeam
    wingattack blizzard crunch aurorabeam aeroblast";

fn template(dex: &Dex, m: &MonSnapshot) -> PokemonSet {
    let species = dex.species.key(m.species).to_owned();
    PokemonSet {
        name: species.clone(),
        species,
        level: m.level,
        moves: vec!["tackle".into()],
        item: String::new(),
        ability: String::new(),
        gender: None,
        happiness: Some(255),
        ivs: None,
        evs: Some(
            ["hp", "atk", "def", "spa", "spd", "spe"]
                .into_iter()
                .map(|s| (s.to_string(), 255))
                .collect(),
        ),
    }
}

// A standardized damage proxy. Do not pass in the simulator's battle state.
fn scores(dex: &Dex, rules: Ruleset, a: &MonSnapshot, d: &MonSnapshot) -> Value {
    let mut b = Battle::from_fixture_with_ruleset(
        dex,
        "1,2,3,4",
        &[template(dex, a)],
        &[template(dex, d)],
        rules,
    )
    .unwrap();
    for (side, m) in [a, d].into_iter().enumerate() {
        let p = &mut b.sides[side].roster[0];
        p.boosts = m.boosts;
        p.hp = (m.hp_frac * p.maxhp as f64).round().max(1.) as i32;
        p.status = m.status;
    }
    let mut scores = json!({});
    for key in MOVES.split_whitespace() {
        let mid = dex
            .moves
            .id(key)
            .unwrap_or_else(|| panic!("unknown attack {key}"));
        let acc = match dex.move_static(mid).accuracy {
            Accuracy::Pct(p) => p,
            Accuracy::AlwaysHits => 100,
        };
        let hit = expected_hit_fraction(
            &b,
            dex,
            PokeId { side: 0, slot: 0 },
            PokeId { side: 1, slot: 0 },
            mid,
        );
        scores[key] = json!([hit.min(acc as f64 / 100.), acc]);
    }
    scores
}

fn evidence(dex: &Dex, rules: Ruleset, actor: usize, lines: &[String]) -> Vec<Value> {
    let mut tr = ProtocolTracker::new_with_ruleset(1 - actor, rules);
    let mut records = vec![];
    let prefix = format!("|move|p{}a: ", actor + 1);
    let mut sampled = std::collections::HashSet::new();
    for (i, line) in lines.iter().enumerate() {
        tr.push_line(dex, line);
        if !line.starts_with("|turn|") {
            continue;
        }
        // Freeze both actives BEFORE the simultaneous choices, even if a
        // faster switch redirects the attack. Only read the announced move.
        let Some((offset, action)) = lines[i + 1..]
            .iter()
            .take_while(|l| !l.starts_with("|turn|"))
            .enumerate()
            .find(|(_, l)| l.starts_with(&prefix))
        else {
            continue;
        };
        if action.contains("|[from]") {
            continue;
        }
        let mut fields = action[prefix.len()..].split('|');
        let name = fields.next().unwrap();
        let x = toid(fields.next().unwrap());
        if !MOVES.split_whitespace().any(|m| m == x) {
            continue;
        }
        let (ours, Some(slot)) = tr.snapshot(actor) else {
            continue;
        };
        let (theirs, Some(other)) = tr.snapshot(1 - actor) else {
            continue;
        };
        let (a, d) = (&ours[slot], &theirs[other]);
        if a.name != name
            || sampled.contains(&slot)
            || a.choiceless
            || d.choiceless
            || matches!(a.status, Status::Slp | Status::Frz | Status::Fnt)
            || a.vols
                .iter()
                .any(|(k, _)| matches!(k.as_str(), "encore" | "disable" | "mimic"))
            || d.vols.iter().any(|(k, _)| k == "substitute")
            || d.hp_frac <= 0.
        {
            continue;
        }
        let obs = ProtocolTracker::observe_protocol_lines(
            dex,
            1 - actor,
            rules,
            &lines[..=i + 1 + offset],
        )
        .unwrap();
        let mut known: Vec<_> = obs.mons()[slot]
            .revealed_moves
            .iter()
            .map(|&m| dex.moves.key(dex.canonical_move_id(m)))
            .collect();
        known.sort();
        if !known.contains(&x.as_str())
            || known
                .iter()
                .any(|k| matches!(*k, "mimic" | "sketch" | "transform"))
        {
            continue;
        }
        sampled.insert(slot);
        records.push(json!({
            "slot": slot, "species": dex.species.key(a.species), "level": a.level,
            "target": dex.species.key(d.species), "turn": tr.turn(),
            "x": x, "known": known, "scores": scores(dex, rules, a, d)
        }));
    }
    records
}

fn extract(dex: &Dex, lines: &[String], side: usize, replay: Option<&Replay>) -> Vec<Value> {
    let rules = replay.map_or(Ruleset::castle_free(), |r| r.ruleset);
    let mut rows = evidence(dex, rules, side, lines);
    let obs = ProtocolTracker::observe_protocol_lines(dex, 1 - side, rules, lines).unwrap();
    for r in &mut rows {
        let slot = r["slot"].as_u64().unwrap() as usize;
        let seen: Vec<_> = obs.mons()[slot]
            .revealed_moves
            .iter()
            .map(|&m| dex.moves.key(dex.canonical_move_id(m)))
            .collect();
        r["seen"] = json!(seen);
        if let Some(rep) = replay {
            let mon = &rep.teams[side][slot];
            assert_eq!(toid(&mon.species), r["species"]);
            let truth: Vec<_> = mon
                .moves
                .iter()
                .map(|m| {
                    dex.moves
                        .key(dex.canonical_move_id(dex.moves.id(&toid(m)).unwrap()))
                })
                .collect();
            assert!(seen.iter().all(|m| truth.contains(m)));
            r["truth"] = json!(truth);
        }
    }
    rows
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dex = Dex::from_json(include_str!("../../../data/gen2stadium2.json")).unwrap();
    let mut out = BufWriter::new(fs::File::create(&args[1]).unwrap());
    let mut games = 0;
    for path in std::io::stdin().lines().map(Result::unwrap) {
        if path.ends_with(".html") {
            let (html, bad) = decode_euc_jp(&fs::read(&path).unwrap());
            assert!(!bad);
            let log = decode_llog(&html, None, &Default::default(), Vocab::shared()).unwrap();
            assert!(log.unknown_lines.is_empty());
            for s in 0..2 {
                let rows = extract(&dex, &log.lines, s, None);
                writeln!(
                    out,
                    "{}",
                    json!({"domain":"pbs","game":games,"side":s,"rows":rows})
                )
                .unwrap();
            }
            games += 1;
        } else {
            let pair: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            for domain in ["blind", "random"] {
                let rep = Replay::decode(&dex, pair[domain].as_str().unwrap()).unwrap();
                let mut b = rep.at(&dex, rep.rounds.len()).unwrap();
                for s in 0..2 {
                    let lines = PlayerChannel::new(1 - s).frame(&mut b, &dex).unwrap().lines;
                    let rows = extract(&dex, &lines, s, Some(&rep));
                    let record = json!({
                        "domain": domain, "game": pair["id"], "dev": pair["dev"],
                        "side": s, "team": pair["teams"][s], "turns": b.turn, "rows": rows
                    });
                    writeln!(out, "{record}").unwrap();
                }
                games += 1;
            }
        }
    }
    out.flush().unwrap();
    println!("{}", json!({"games":games}));
}
