//! Wire-level contracts for Castle's HTTP response and six-record PD0 formats.
use nc2000_bot_cli::assets::{load_dex, load_learnsets};
use nc2000_bot_cli::castle::http::{encode_form_euc_jp, parse_http_response, prepare_castle_team};
use nc2000_bot_cli::teams::{embedded_v4_pool, import_showdown_txt};
use nc2000_engine::rules::Ruleset;

#[test]
fn euc_jp_form_and_response_use_wire_byte_lengths() {
    assert_eq!(
        encode_form_euc_jp(&[("名", "あ +&=")]),
        "%CC%BE=%A4%A2+%2B%26%3D"
    );
    let mut cookies = Vec::new();
    let reply = parse_http_response(
        b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\nSet-Cookie: id=1\r\n\r\n\xa4\xa2",
        |v| cookies.push(v.to_owned()),
    )
    .unwrap();
    assert_eq!(reply.html, "あ");
    assert_eq!(cookies, ["id=1"]);
    assert!(
        parse_http_response(b"HTTP/1.0 200 OK\r\nContent-Length: 3\r\n\r\nAB", |_| {}).is_err()
    );
}

#[test]
fn status_line_requires_an_http_version() {
    let result = parse_http_response(b"Castle 200 OK\r\n\r\npage", |_| {});
    assert!(
        result.is_err(),
        "accepted a non-HTTP status line: {result:?}"
    );
}

#[test]
fn malformed_content_length_is_an_error() {
    let result = parse_http_response(
        b"HTTP/1.0 200 OK\r\nContent-Length: many\r\n\r\npage",
        |_| {},
    );
    assert!(result.is_err(), "accepted an invalid length: {result:?}");
}

#[test]
fn parser_does_not_deliver_bytes_beyond_declared_body() {
    let result = parse_http_response(
        b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nokextra",
        |_| {},
    );
    if let Ok(reply) = result {
        assert_eq!(reply.html, "ok");
    }
}

#[test]
fn linefeed_only_headers_end_before_blank_lines_in_html() {
    let raw = b"HTTP/1.0 200 OK\nContent-Type: text/html\n\nfirst\r\n\r\nsecond";
    assert_eq!(
        parse_http_response(raw, |_| {}).unwrap().html,
        "first\r\n\r\nsecond"
    );
}

#[test]
fn pd0_record_preserves_slot_order_hp_effort_and_inert_item() {
    let dex = load_dex();
    let mut team = embedded_v4_pool().teams.remove(0).sets;
    let slot = team.iter().position(|s| s.species == "Snorlax").unwrap();
    team[slot] = import_showdown_txt("Snorlax @ Bitter Berry\nLevel: 50\n- Rest", &dex)
        .unwrap()
        .remove(0);
    let (_, cookie) =
        prepare_castle_team(&team, &dex, &load_learnsets(), Ruleset::castle_free()).unwrap();
    let records: Vec<_> = cookie.strip_prefix("1_x_").unwrap().split("_x_").collect();
    assert_eq!(records.len(), 6);
    assert!(records.iter().all(|r| r.split('_').count() == 26));
    assert_eq!(
        records[slot],
        "143_50_F_F_F_F_63_63_63_63_63_157_0_0_0_16_0_0_0_3_0_0_0_266_0_84"
    );
}

#[test]
fn sketch_encodes_zero_pp_ups() {
    let dex = load_dex();
    let mut team = embedded_v4_pool().teams.remove(0).sets;
    team[0] = import_showdown_txt("Smeargle\nLevel: 50\n- Sketch", &dex)
        .unwrap()
        .remove(0);
    let (_, cookie) =
        prepare_castle_team(&team, &dex, &load_learnsets(), Ruleset::castle_free()).unwrap();
    let fields: Vec<_> = cookie.split("_x_").nth(1).unwrap().split('_').collect();
    assert_eq!((fields[0], fields[11], fields[15]), ("235", "167", "1"));
    assert_eq!(fields[19], "0", "Sketch disallows PP Ups");
}
