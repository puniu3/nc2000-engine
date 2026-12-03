use refuge_wasm::{JsMonSpec, RefugeCore};
use serde_json::{json, Value};

fn core() -> RefugeCore {
    let team: Vec<JsMonSpec> = ["pikachu", "pichu", "ditto"]
        .map(|species| {
            serde_json::from_value(json!({
                "speciesId": species, "level": 1, "moves": ["splash"],
                "ppups": [0], "itemId": "surfmail",
            }))
            .unwrap()
        })
        .into();
    RefugeCore::new("AlphaRed".into(), "Trainer".into(), team, 1, 307, 577).unwrap()
}

fn iterations(status: &Value) -> u64 {
    status["iterations"].as_u64().unwrap()
}

#[test]
fn pondering_is_invisible_in_seeded_battle_state_and_logs() {
    let mut hot = core();
    let mut cold = core();
    let preview = cold.snapshot_json();
    assert_eq!(preview, hot.snapshot_json());
    assert_eq!(
        hot.ponder_step(0),
        json!({
            "active": true, "done": false, "iterations": 0, "target": 577, "isPreview": true,
        })
    );
    let partial = hot.ponder_step(53);
    assert_eq!(iterations(&partial), 53);
    assert!(hot.select_teams(1, 1, 2).is_err());
    assert_eq!(preview, hot.snapshot_json());
    assert_eq!(hot.ponder_step(0), partial);
    assert_eq!(hot.ponder_step(u32::MAX)["iterations"], 577);

    let mut snap = cold.select_teams(3, 2, 1).unwrap();
    assert_eq!(snap, hot.select_teams(3, 2, 1).unwrap());
    let mut saw_wait = false;
    for decision in 0..30 {
        if snap["phase"] == "FINISHED" {
            break;
        }
        let initial = hot.ponder_step(0);
        assert_eq!(iterations(&initial), 0);
        assert_eq!(initial["isPreview"], false);
        if snap["phase"] == "CHANGE" && initial["active"] == false {
            saw_wait = true;
            assert_eq!(initial["done"], true);
            assert_eq!(hot.ponder_step(u32::MAX), initial);
        }
        let budget = if decision % 2 == 0 { 17 } else { u32::MAX };
        let current = hot.ponder_step(budget);
        assert!(iterations(&current) <= u64::from(budget));
        assert_eq!(snap, hot.snapshot_json());
        assert_eq!(cold.export_protocol_log(), hot.export_protocol_log());
        if decision == 0 {
            assert!(hot.submit_option("no-such-option").is_err());
            assert_eq!(hot.ponder_step(0), current);
        }

        let option = snap["options"]
            .as_array()
            .unwrap()
            .iter()
            .find(|option| option["disabled"] == false)
            .unwrap()["value"]
            .as_str()
            .unwrap();
        let hot_snap = hot.submit_option(option).unwrap();
        snap = cold.submit_option(option).unwrap();
        assert_eq!(snap, hot_snap, "snapshot diverged at decision {decision}");
        assert_eq!(cold.export_protocol_log(), hot.export_protocol_log());
    }
    assert!(
        saw_wait,
        "fixture must exercise a player-only forced switch"
    );
    assert_eq!(snap["phase"], "FINISHED");
    let idle = json!({
        "active": false, "done": true, "iterations": 0, "target": 0, "isPreview": false,
    });
    assert_eq!(hot.ponder_step(0), idle);
    assert_eq!(hot.ponder_step(u32::MAX), idle);
    assert_eq!(hot.snapshot_json(), snap);
}

#[test]
fn installing_rematch_evidence_restarts_an_inflight_preview() {
    let mut previous = core();
    previous.select_teams(3, 2, 1).unwrap();
    let evidence = previous.export_protocol_log();

    let mut cold = core();
    let mut hot = core();
    assert_eq!(iterations(&hot.ponder_step(19)), 19);
    assert!(hot.set_rematch_protocol_lines(&evidence));
    assert!(cold.set_rematch_protocol_lines(&evidence));
    assert_eq!(iterations(&hot.ponder_step(0)), 0);
    assert_eq!(hot.ponder_step(u32::MAX)["done"], true);

    let expected = cold.select_teams(3, 2, 1).unwrap();
    assert_eq!(expected["rematchActive"], true);
    assert_eq!(hot.select_teams(3, 2, 1).unwrap(), expected);
    assert_eq!(hot.export_protocol_log(), cold.export_protocol_log());
}
