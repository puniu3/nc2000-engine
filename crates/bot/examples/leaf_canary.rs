//! Re-score canary_collect JSONL with the current frozen leaf. Each output row is
//! one game. The public covariates use the same observations as the players.
//! Only the leaf itself sees the realized sets, as in a search determinization.
//! --trace-leaf records private network inputs only for direct evaluations.
//! Never include these in the public canary inputs.
use nc2000_bot::{
    compact_az::{
        eval_cf_perish_patch_logit, eval_cf_value_logit_from_features,
        evaluate_cf_value_resolving_switches, extract_raw_value_features,
    },
    compiled_preview::policy_epoch_for,
    import::announce_hp,
    player_state::LocalPlayer,
    tempo::TempoMatchCache,
    Observer,
};
use nc2000_engine::{
    battle::Outcome,
    compact::{is_compact_tree_supported, timer_idx, vol_bit, CompactBattle, MatchTable},
    dex::Dex,
    replay::Replay,
    state::{stat_idx::*, Battle, RequestState, Status},
};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

fn features(b: &Battle, dex: &Dex, s: usize, opp_view: &Observer) -> Value {
    let side = &b.sides[s];
    let active = side.active.unwrap() as usize;
    let a = &side.roster[active];
    assert_eq!(side.roster.len(), opp_view.mons().len());
    assert!(opp_view.mons()[active].appeared);
    let vol = |name| dex.conds_id(name).is_some_and(|id| a.has_volatile(id));
    let screen = |name| {
        dex.conds_id(name)
            .is_some_and(|id| side.has_side_condition(id))
    };
    let hp = |m: &nc2000_engine::state::Pokemon| announce_hp(m.hp, m.maxhp, 100);
    let mut seen = 0;
    let mut team_hp = 300;
    let mut moves = 0;
    let mut items = 0;
    let mut level = 0;
    let mut lefties = 0;
    let mut rest = 0;
    let mut sleeping = 0;
    let mut status = 0;
    for (p, obs) in side.roster.iter().zip(opp_view.mons()) {
        assert_eq!(p.base_species, obs.species);
        if !obs.appeared {
            continue;
        }
        seen += 1;
        team_hp -= 100 - hp(p);
        moves += obs.revealed_moves.len();
        items += i32::from(obs.item.original.is_some());
        if p.hp == 0 {
            continue;
        }
        level += i32::from(obs.level) - 50;
        sleeping += i32::from(p.status == Status::Slp);
        status += i32::from(p.status != Status::None);
        lefties += i32::from(
            obs.item
                .current
                .flatten()
                .is_some_and(|i| dex.items.key(i) == "leftovers"),
        );
        rest += i32::from(
            obs.revealed_moves
                .iter()
                .any(|&mv| dex.moves.key(mv) == "rest"),
        );
    }
    json!({
        "alive":side.pokemon_left, "seen":seen, "moves":moves, "items":items,
        "team_hp":team_hp, "active_hp":hp(a), "level_excess":level,
        "fainted_active":a.hp == 0, "status":status, "asleep":sleeping,
        "slp_active":a.status == Status::Slp, "par":a.status == Status::Par,
        "poison_burn":matches!(a.status,Status::Psn|Status::Tox|Status::Brn),
        "atk":a.boosts[ATK], "def":a.boosts[DEF], "spe":a.boosts[SPE],
        "spa":a.boosts[SPA], "spd":a.boosts[SPD], "eva":a.boosts[EVA],
        "sub":vol("substitute"), "confused":vol("confusion"), "perish":vol("perishsong"),
        "seeded":vol("leechseed"), "spikes":screen("spikes"), "reflect":screen("reflect"),
        "light_screen":screen("lightscreen"), "leftovers":lefties, "rest":rest,
    })
}

fn trace_leaf(
    b: &Battle,
    dex: &Dex,
    cb: &CompactBattle,
    table: &MatchTable,
    tc: &TempoMatchCache,
) -> Value {
    let (x0, x1) = extract_raw_value_features(cb, table, Some(tc));
    let z = eval_cf_value_logit_from_features(&x0, &x1);
    let patch = eval_cf_perish_patch_logit(cb, table, &x0, &x1);
    let mut record = json!({"x":[x0.as_slice(),x1.as_slice()],"z":z,"patch":patch});

    // Isolate x[27] only where one actual condition sets it on one side.
    if x0[27] == x1[27] {
        return record;
    }
    let s = usize::from(x1[27] > x0[27]);
    let active = s * 3 + cb.sides[s].active_idx as usize;
    let flag =
        cb.mons[active].vol_flags & (vol_bit::LEECH_SEED | vol_bit::CONFUSION | vol_bit::CURSE);
    if flag.count_ones() != 1 {
        return record;
    }
    let mut alt = *cb;
    alt.mons[active].vol_flags &= !flag;
    if flag == vol_bit::CONFUSION {
        alt.mons[active].timers[timer_idx::CONFUSION] = 0;
    }
    let (a0, a1) = extract_raw_value_features(&alt, table, Some(tc));
    let mut expected = [x0, x1];
    expected[s][27] = 0.;
    if expected == [a0, a1] {
        let p = evaluate_cf_value_resolving_switches(&alt, table, Some(tc), 1.);
        let side = &b.sides[s];
        let species = dex
            .species
            .key(side.roster[side.active.unwrap() as usize].species);
        record["clear"] = json!({"p":p,"z":eval_cf_value_logit_from_features(&a0,&a1),
                                  "species":species});
    }
    record
}

fn export(dex: &Dex, mut g: Value, trace: bool) -> Value {
    let r = Replay::decode(dex, g["blind"].as_str().unwrap()).unwrap();
    assert!(!r.open);
    assert_eq!(r.ruleset.canonical_id(), g["rules"]);
    assert_eq!(policy_epoch_for(r.ruleset), g["epoch"]);
    let ds = g["decisions"].as_array().unwrap();
    assert_eq!(ds.len(), r.rounds.len());
    assert_eq!(ds[0]["n"], json!([g["preview"], g["preview"]]));
    let mut b = r.initial(dex).unwrap();
    for (s, side) in b.sides.iter().enumerate() {
        let mut species: Vec<_> = side
            .roster
            .iter()
            .map(|p| dex.species.key(p.base_species))
            .collect();
        species.sort_unstable();
        assert_eq!(json!(species), g["shells"][s]);
    }
    let mut players = [0, 1].map(|s| LocalPlayer::new(&b, dex, s).unwrap());
    let mut frames = vec![];
    let mut skipped = 0;
    for (i, d) in ds.iter().enumerate() {
        assert_eq!(d["turn"], b.turn);
        if i > 0 {
            for s in 0..2 {
                let n = d["n"][s].as_u64().unwrap();
                assert!(n <= g["cap"].as_u64().unwrap());
                assert!(n > 0 || d["q"][s].is_null());
            }
            for (local, obs) in &mut players {
                local.observe(&b, dex, obs).unwrap();
            }
            // Production bypasses the network at <=3. Include forced replacements.
            if b.sides[0].pokemon_left + b.sides[1].pokemon_left >= 4 {
                let switch = b.request_state == RequestState::Switch;
                let mut seed_effect = None;
                let mut network = None;
                let v = if is_compact_tree_supported(&b, dex) {
                    let (table, cb) = CompactBattle::from_battle(&b, dex);
                    let tc = TempoMatchCache::build(&cb, &table);
                    let p = evaluate_cf_value_resolving_switches(&cb, &table, Some(&tc), 1.);
                    assert!((0.0..=1.0).contains(&p));
                    // Sensitivity of the frozen evaluator only. Never play or
                    // train on a board with one of these synthetic flag edits.
                    if !switch {
                        let active = [0, 1].map(|s| s * 3 + cb.sides[s].active_idx as usize);
                        if trace {
                            network = Some(trace_leaf(&b, dex, &cb, &table, &tc));
                        }
                        let seeded =
                            active.map(|i| cb.mons[i].vol_flags & vol_bit::LEECH_SEED != 0);
                        if seeded[0] != seeded[1] {
                            let side = usize::from(seeded[1]);
                            let delta = |flag| {
                                let mut alt = cb;
                                let flags = &mut alt.mons[active[side]].vol_flags;
                                *flags = (*flags & !vol_bit::LEECH_SEED) | flag;
                                let q = evaluate_cf_value_resolving_switches(
                                    &alt,
                                    &table,
                                    Some(&tc),
                                    1.,
                                );
                                if side == 0 {
                                    p - q
                                } else {
                                    q - p
                                }
                            };
                            seed_effect = Some(json!({"vs_clear":delta(0),
                                "vs_confusion":delta(vol_bit::CONFUSION), "vs_curse":delta(vol_bit::CURSE)}));
                        }
                    }
                    Some(p)
                } else {
                    skipped += 1;
                    None
                };
                let sides = [0, 1].map(|s| features(&b, dex, s, &players[1 - s].1));
                let q = (!switch && d["q"].as_array().unwrap().iter().all(Value::is_number))
                    .then_some(&d["q"]);
                let mut frame = json!({"round":i,"turn":b.turn,"switch":switch,"v":v,"sides":sides,"q":q,
                        "seed_effect":seed_effect});
                if let Some(record) = network {
                    frame["network"] = record;
                }
                frames.push(frame);
            }
        }
        r.apply(dex, &mut b, i).unwrap();
    }
    let y = b.outcome().map(|o| match o {
        Outcome::P1Win => 1.,
        Outcome::P2Win => 0.,
        Outcome::Tie => 0.5,
    });
    assert_eq!(json!(y), g["y"]);
    assert_eq!(b.turn, g["turn"]);
    g.as_object_mut().unwrap().remove("decisions");
    g.as_object_mut().unwrap().remove("blind");
    g["frames"] = Value::Array(frames);
    g["unsupported"] = json!(skipped);
    g
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let trace = args.last().is_some_and(|a| a == "--trace-leaf");
    assert_eq!(
        args.len(),
        3 + usize::from(trace),
        "expected INPUT.jsonl OUTPUT.jsonl [--trace-leaf]"
    );
    let dex = Dex::from_json(include_str!("../../../data/gen2stadium2.json")).unwrap();
    let input = BufReader::new(File::open(&args[1]).unwrap());
    let mut out = BufWriter::new(File::create_new(&args[2]).unwrap());
    let mut n = 0;
    for line in input.lines() {
        let g = serde_json::from_str(&line.unwrap()).unwrap();
        let mut report = export(&dex, g, trace);
        if trace && n == 0 {
            // Save the frozen weights once per shard, in original neuron order.
            use nc2000_bot::compact_cf_weights::*;
            report["weights"] = json!({
                "lin":CF_V_W_LIN.as_slice(), "out":CF_V_W_OUT.as_slice(),
                "b1":CF_V_B1.as_slice(), "b2":CF_V_B2.as_slice(),
                "p1":CF_V_W1_PLUS_T.each_ref().map(|r| r.as_slice()).as_slice(),
                "m1":CF_V_W1_MINUS_T.each_ref().map(|r| r.as_slice()).as_slice(),
                "p2":CF_V_W2_PLUS_T.as_slice(), "m2":CF_V_W2_MINUS_T.as_slice()
            });
        }
        writeln!(out, "{report}").unwrap();
        n += 1;
    }
    out.flush().unwrap();
    println!("{}", json!({"games":n}));
}
