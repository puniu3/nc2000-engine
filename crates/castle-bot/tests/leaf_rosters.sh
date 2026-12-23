#!/bin/sh
# Run from the workspace root. Attach a test to the private example helpers.
set -eu
name="leaf_rosters_$$"
test_file="crates/bot/tests/$name.rs"
set -C
: > "$test_file"
trap 'rm -f "$test_file"' EXIT
cat crates/bot/examples/leaf_audit.rs >> "$test_file"
cat >> "$test_file" <<'RUST'

#[test]
fn audit_rosters_obey_castle_level_cap() {
    let mut bad = Vec::new();
    let mut total = 0;
    for (s, info) in collect_states(120) {
        if s.turn() != 1 || s.phase() != Phase::Normal { continue; }
        for team in info.teams {
            total += 1;
            let levels = team.map(|m| m.level());
            if levels.iter().sum::<u8>() > 155 {
                bad.push((total, levels));
            }
        }
    }
    assert_eq!(total, 240);
    assert!(bad.is_empty(), "{}/{total} over cap, first {:?}", bad.len(), bad[0]);
}
RUST
cargo test -q -j 1 -p gen2-castle-bot --test "$name" audit_rosters_obey_castle_level_cap
