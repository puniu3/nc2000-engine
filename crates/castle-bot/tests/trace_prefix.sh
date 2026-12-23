#!/bin/sh
# Run from the workspace root with sh crates/bot/tests/trace_prefix.sh.
# Test private prefix replay without editing chance.rs or exposing new APIs.
set -eu
name="trace_prefix_$$"
test_file="crates/bot/tests/$name.rs"
set -C
: > "$test_file"
trap 'rm -f "$test_file"' EXIT
cat crates/bot/src/chance.rs >> "$test_file"
cat >> "$test_file" <<'RUST'

use gen2_castle_bot::stall;

#[test]
fn probability_below_nine_survived_hits() {
    use gen2_castle_engine::{init_battle, Gen5Rng, MonStatic};
    use gen2_castle_engine::dex_data::{species_from_name,move_from_name,item_from_name,TYPE_DARK};
    // A speed tie and two 5-hit Spike Cannons. Both Cloyster are at 1 HP.
    let m = MonStatic::new(species_from_name("Cloyster").unwrap(),50,156,
        [146,231,136,96,121],[move_from_name("Spike Cannon").unwrap(),0,0,0],
        item_from_name("Focus Band").unwrap(),1,TYPE_DARK,70,255);
    let team = [m,MonStatic::default(),MonStatic::default()];
    let info = BattleStatic::new(team,team);
    let mut s = init_battle(&info,&mut Gen5Rng::new(1));
    for side in 0..2 { s.mons[side][0].set_hp(1); }

    // Condition on nine noncrits, roll 217, Focus Band successes. This exact
    // prefix can be queued by choosing the ninth Focus Band sibling at index 29.
    let mut prefix = vec![0,7]; // speed tie, five hits
    prefix.extend([0,0,1].repeat(5));
    prefix.push(7);
    prefix.extend([0,0,1].repeat(4));
    assert_eq!(prefix.len(),30);
    let mut rng = TraceRng::new(&prefix,DamageRollMode::Exact39);
    step_noop(&mut s,&info,[Action(0);2],&mut rng);
    assert_eq!(rng.pos,33);
    let mut heap = BinaryHeap::new();
    enqueue_branches(&mut heap,&rng);
    let siblings: f64 = heap.iter().map(|b| b.prob*f64::from(b.val_end-b.val_cur)).sum();
    let prefix_p = 0.5/64.0 * (239.0_f64/256.0/39.0*30.0/256.0).powi(9);
    let accounted = (rng.path_prob + siblings)/prefix_p;
    assert!((accounted-1.0).abs()<1e-12,
        "conditional mass={accounted}, queued={}, prefix mass={prefix_p:e}",heap.len());
}
RUST
cargo test -q -p gen2-castle-bot --test "$name" probability_below_nine_survived_hits
