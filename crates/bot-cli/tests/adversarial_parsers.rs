use castle_wire::{
    decode_euc_jp, decode_http, decode_llog, decode_page, decode_pdat, decode_preview, HttpWire,
    LlogOptions, PageState, RoomUrl, TurnPhase, Vocab,
};
use nc2000_bot_cli::{
    assets::load_dex,
    config::sanitize_forgiving_json,
    discord::gateway_url_with_params,
    teams::import_showdown_txt,
};
use std::{fs, path::PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn fixture(name: &str) -> Option<String> {
    let dir = root().join("crates/bot-cli/tests/fixtures/castle_live_v1");
    if !dir.exists() {
        eprintln!("captured fixture directory absent; skipping fixture checks");
        return None;
    }
    Some(fs::read_to_string(dir.join(name)).unwrap())
}
fn classify(html: String) -> PageState {
    let room = RoomUrl::parse("http://example.invalid/PBS/_/K/PS.cgi").unwrap();
    decode_page(
        &HttpWire {
            status_code: 200,
            location: String::new(),
            set_cookies: Vec::new(),
            html,
            had_encoding_errors: false,
        },
        &room,
        Vocab::shared(),
    )
}

#[test]
fn captured_forms_and_rosters() {
    let Some(check) = fixture("05_preview_check.html") else {
        return;
    };
    assert!(matches!(
        classify(check.clone()),
        PageState::PreviewCheck(_)
    ));
    let p = decode_preview(&check, Vocab::shared()).unwrap();
    assert_eq!((&*p.p1_name, &*p.p2_name), ("nc2smoke1", "nc2smoke2"));
    assert_eq!((p.p1_mons.len(), p.p2_mons.len()), (6, 6));
    let pdat = decode_pdat(&fixture("08_pdat_live.html").unwrap(), Vocab::shared()).unwrap();
    assert_eq!(pdat.mons.len(), 3);
    assert_eq!(pdat.foe_remaining, Some(3));
    assert_eq!(pdat.mons[0].species_id.as_deref(), Some("zapdos"));
    assert_eq!((pdat.mons[0].hp, pdat.mons[0].max_hp), (196, 196));
    for (file, kind, now, options) in [
        ("07_battle_turn0.html", TurnPhase::Input, "", 6),
        ("10_battle_turn1.html", TurnPhase::Input, "1", 6),
        ("11_forced_switch_multi.html", TurnPhase::Change, "3", 2),
        ("13_forced_switch_double_ko.html", TurnPhase::Change, "7", 2),
    ] {
        let html = fixture(file).unwrap();
        let page = classify(html);
        let PageState::BattleTurn(form) = page else {
            panic!("{file}: expected BattleTurn, got {page:?}");
        };
        assert_eq!(form.phase, kind, "{file}");
        assert_eq!(form.now_token, now, "{file}");
        assert_eq!(form.options.len(), options, "{file}: {:?}", form.options);
    }
    for file in [
        "09_llog_turn0_live.html",
        "12_llog_midgame_live.html",
        "14_llog_final_win.html",
    ] {
        let html = fixture(file).unwrap();
        let result = decode_llog(&html, None, &LlogOptions::default(), Vocab::shared()).unwrap();
        assert_eq!(result.players, ["nc2smoke1", "nc2smoke2"], "{file}");
        assert!(
            result.lines.iter().any(|l| l.starts_with("|switch|")),
            "{file}"
        );
    }
}

#[test]
fn entire_local_castle_corpus_produces_structurally_valid_protocol() {
    let dir = root().join("data/pbs-castle-logs/logs");
    if !dir.exists() {
        eprintln!("local Castle corpus absent; skipping corpus checks");
        return;
    }
    let mut entries: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "html"))
        .collect();
    entries.sort();
    assert!(!entries.is_empty(), "corpus directory is present but empty");
    let mut errors = Vec::new();
    for path in &entries {
        let bytes = fs::read(path).unwrap();
        let (html, bad) = decode_euc_jp(&bytes);
        if bad {
            errors.push(format!("{}: invalid EUC-JP", path.display()));
            continue;
        }
        match decode_llog(&html, None, &LlogOptions::default(), Vocab::shared()) {
            Err(e) => errors.push(format!("{}: {e}", path.display())),
            Ok(r) => {
                if r.rosters.iter().any(|v| v.is_empty())
                    || !r.lines.iter().any(|s| s.starts_with("|switch|"))
                {
                    errors.push(format!("{}: empty roster or no switch", path.display()));
                }
                for line in &r.lines {
                    if line.contains('\n') || line.contains('\r') {
                        errors.push(format!(
                            "{}: newline in protocol line {line:?}",
                            path.display()
                        ));
                    }
                }
            }
        }
    }
    assert!(
        errors.is_empty(),
        "{} of {} logs failed:\n{}",
        errors.len(),
        entries.len(),
        errors.join("\n")
    );
}

#[test]
fn pdat_ignores_commented_out_rows() {
    let Some(html) = fixture("08_pdat_live.html") else {
        return;
    };
    let commented = format!("<!-- {html} -->");
    let parsed = decode_pdat(&commented, Vocab::shared()).unwrap();
    assert!(
        parsed.mons.is_empty() && parsed.foe_remaining.is_none(),
        "commented PDAT leaked into state: {parsed:?}"
    );
}

#[test]
fn conflicting_http_content_lengths_are_rejected() {
    let response = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\nok!!";
    assert!(
        decode_http(response).is_err(),
        "ambiguous message framing was accepted"
    );
}

#[test]
fn unfinished_json_comment_is_not_silently_accepted() {
    let sanitized = sanitize_forgiving_json("{\"token\":\"abc\"} /* unfinished");
    assert!(
        serde_json::from_str::<serde_json::Value>(&sanitized).is_err(),
        "truncated config was accepted: {sanitized}"
    );
}

#[test]
fn invalid_team_iv_does_not_silently_become_default() {
    let sets = import_showdown_txt("Snorlax\nIVs: 999 Atk\n- Rest\n", &load_dex());
    assert!(sets.is_err(), "invalid IV silently ignored: {sets:?}");
}

#[test]
fn discord_gateway_query_retains_routing_and_overrides_protocol() {
    let url = gateway_url_with_params(Some(
        "wss://gateway.discord.gg/?region=japan&v=8&encoding=etf",
    ));
    let url = url::Url::parse(&url).unwrap();
    let pairs: Vec<_> = url.query_pairs().collect();
    assert_eq!(pairs.iter().filter(|(k, _)| k == "v").count(), 1);
    assert!(pairs.iter().any(|(k, v)| k == "region" && v == "japan"));
    assert!(pairs.iter().any(|(k, v)| k == "v" && v == "10"));
    assert!(pairs.iter().any(|(k, v)| k == "encoding" && v == "json"));
}
