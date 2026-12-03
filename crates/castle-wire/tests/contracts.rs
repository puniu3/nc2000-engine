//! Wire, page, and submission contracts from §§2–6 of castle-wire-spec.md.
mod common;

use castle_wire::*;
use common::*;
use serde_json::json;

#[test]
fn byte_framing_precedes_euc_jp_and_preserves_the_body_boundary() {
    let raw = b"HTTP/1.0 200 OK\nsEt-CoOkIe: a=1\nset-cookie: b=2\n\n\xa4\xa2\r\n\r\nx";
    let w = decode_http(raw).unwrap();
    assert_eq!(w.html, "あ\r\n\r\nx");
    assert_eq!(w.set_cookies, ["a=1", "b=2"]);
    assert!(!w.had_encoding_errors);
    assert_eq!(
        decode_http(b"HTTP/1.0 200\r\nContent-Length: 2\r\nContent-Length: 02\r\n\r\n\xa4\xa2X")
            .unwrap()
            .html,
        "あ"
    );
    let w = decode_http(b"HTTP/1.0 200\nContent-Length: 1\n\n\xa4\xa2").unwrap();
    assert!(w.had_encoding_errors);
    assert_eq!(w.html, "�");
    let chunked=b"HTTP/1.0 200\nTransfer-Encoding: CHUNKED\nContent-Length: 50\n\n1;x=a\r\n\xa4\r\n1\n\xa2\n0\n";
    assert_eq!(decode_http(chunked).unwrap().html, "あ");
    for raw in [
        &b""[..],
        b"HTTP/1.0 200\n",
        b"MAIL/1 200\n\nx",
        b"HTTP/1.0 yes\n\nx",
        b"HTTP/1.0 200\nContent-Length: x\n\nx",
    ] {
        assert!(decode_http(raw).is_err(), "{raw:?}");
    }
    assert!(matches!(
        decode_http(b"HTTP/1.0 200\nContent-Length: 3\nContent-Length: 4\n\nabc"),
        Err(WireError::ConflictingContentLength { .. })
    ));
    assert!(matches!(
        decode_http(b"HTTP/1.0 200\nContent-Length: 3\n\nab"),
        Err(WireError::TruncatedBody {
            got: 2,
            expected: 3
        })
    ));
    for body in ["1\na\n", "2\na", "1\rax\n0\n", "xy\n", "1\na!\n0\n"] {
        let raw = format!("HTTP/1.0 200\nTransfer-Encoding: chunked\n\n{body}");
        assert_eq!(
            decode_http(raw.as_bytes()).unwrap_err(),
            WireError::TruncatedChunkedBody
        );
    }
    assert_eq!(
        decode_http(b"HTTP/1.0 200\n\n").unwrap_err(),
        WireError::EmptyOkBody
    );
    assert_eq!(
        decode_http(b"HTTP/1.0 404\n\n").unwrap_err(),
        WireError::HttpStatus(404)
    );
    assert_eq!(
        decode_http(b"HTTP/1.0 302\nLOCATION: /other \n\n")
            .unwrap()
            .location,
        "/other"
    );
}

#[test]
fn registration_uses_the_captured_directory_and_exact_euc_jp_form_bytes() {
    let ctx = context();
    let w = HttpWire::redirect(302, "../../../_/PDINPUT.cgi?sim=%A4%A2+%2B#part");
    let p = decode_page(&w, &ctx.room_url, Vocab::shared());
    let base = "http://castle.invalid/_/PDINPUT.cgi";
    assert_eq!(
        commit_action(&p, &ActionCommit::RegisterParty { slot: 1 }, &ctx).unwrap(),
        HttpOp::PostRaw {
            url: base.into(),
            body: "ACTION=RE&CBAN=1&PD=&sim=%A4%A2+%2B&CH=on&submit=%B7%E8%C4%EA".into()
        }
    );
    assert!(matches!(
        commit_action(&p, &ActionCommit::RegisterParty { slot: 0 }, &ctx),
        Err(CommitError::InvalidPartySlot(0))
    ));
    let back = HttpWire::redirect(302, "next.cgi?step=1");
    assert_eq!(
        resolve_pdinput_return(&back, base, &ctx.room_url).unwrap(),
        HttpOp::Get {
            url: "http://castle.invalid/_/next.cgi?step=1".into()
        }
    );
    assert_eq!(
        resolve_pdinput_return(&HttpWire::ok_html("done"), base, &ctx.room_url).unwrap(),
        HttpOp::Get { url: ROOM.into() }
    );
    for origin in [
        "http://other.invalid",
        "http://castle.invalid:81",
        "https://castle.invalid",
    ] {
        for (path, action) in [
            ("/PDINPUT.cgi", ActionCommit::RegisterParty { slot: 1 }),
            ("/next.cgi", ActionCommit::FollowRedirect),
        ] {
            let foreign = HttpWire::redirect(302, format!("{origin}{path}"));
            let page = decode_page(&foreign, &ctx.room_url, Vocab::shared());
            assert!(matches!(
                commit_action(&page, &action, &ctx),
                Err(CommitError::CrossOriginRedirect { .. })
            ));
            assert!(matches!(
                resolve_pdinput_return(&foreign, base, &ctx.room_url),
                Err(CommitError::CrossOriginRedirect { .. })
            ));
        }
    }
    assert!(same_origin(ROOM, "http://CASTLE.invalid:80/other"));
    assert_eq!(
        encode_form_euc_jp(&[("決定", " +&"), ("*-._~", "あ")]),
        "%B7%E8%C4%EA=+%2B%26&*-._%7E=%A4%A2"
    );
    for (alias, tag) in [("第一", "C"), ("第６", "H"), ("第3", "E"), ("ｋ", "K")] {
        assert_eq!(RoomUrl::parse(alias).unwrap().room_tag(), tag);
    }
    assert!(RoomUrl::parse("https://castle.invalid").is_err());
    assert_eq!(
        RoomUrl::parse(&format!("{ROOM}?old=x#f")).unwrap().as_str(),
        ROOM
    );
    assert_eq!(
        url_with_action(&format!("{ROOM}?old=x#f"), "LLOG").unwrap(),
        format!("{ROOM}?ACTION=LLOG")
    );
}

#[test]
fn pd0_golden_records_have_all_26_fields_in_wire_order() {
    let slot: TeamSlotSpec =
        serde_json::from_value(json!({"species":"Pikachu","level":50,"item":"Bitter Berry",
        "moves":["Hidden Power Ice","Sketch","Struggle"], "ivs":{"atk":3,"def":4,"spe":6,"spd":8},
        "evs":{"hp":5,"atk":16,"def":8,"spe":12,"spd":20}}))
        .unwrap();
    // DVs 1/2/3/4 give HP DV 10. A 50th-level Pikachu with one HP effort unit has 105 HP.
    let first = "25_50_1_2_3_4_1_4_2_3_5_238_167_166_0_24_1_1_0_3_0_0_0_105_0_84";
    let plain: TeamSlotSpec = serde_json::from_value(
        json!({"species":"Snorlax","level":55,"item":"Ice Berry","moves":["Tackle"]}),
    )
    .unwrap();
    let rest = "143_55_F_F_F_F_63_63_63_63_63_34_0_0_0_56_0_0_0_3_0_0_0_292_0_81";
    let mut team = vec![plain; 6];
    team[0] = slot.clone();
    let expected = format!("1_x_{first}{}", format!("_x_{rest}").repeat(5));
    assert_eq!(encode_pd0_cookie(&team, Vocab::shared()).unwrap(), expected);
    assert_eq!(
        cli_json(&["encode-pd0"], &serde_json::to_vec(&team).unwrap()),
        json!({"pd0":expected})
    );
    assert_eq!(
        encode_pd0_records(&team[..1], Vocab::shared()).unwrap(),
        format!("1_x_{first}")
    );
    assert!(encode_pd0_cookie(&team[..5], Vocab::shared()).is_err());
    assert!(encode_pd0_records(&[], Vocab::shared()).is_err());
    assert!(encode_pd0_records(&vec![slot.clone(); 7], Vocab::shared()).is_err());
    for change in [
        json!({"moves":["Hidden Power Fire","Hidden Power Ice"]}),
        json!({"item":"missing"}),
        json!({"species":"missing"}),
        json!({"moves":["missing"]}),
        json!({"level":0}),
        json!({"level":101}),
        json!({"moves":["Tackle","Sketch","Surf","Rest","Curse"]}),
    ] {
        let mut value = serde_json::to_value(&slot).unwrap();
        for (k, v) in change.as_object().unwrap() {
            value[k] = v.clone();
        }
        let bad = serde_json::from_value(value).unwrap();
        assert!(
            encode_pd0_records(&[bad], Vocab::shared()).is_err(),
            "{change}"
        );
    }
}

#[test]
fn vocabulary_resolves_gender_dash_width_and_distinct_item_codes() {
    let v = Vocab::shared();
    for (s, id) in [
        ("ニドラン♂", "nidoranm"),
        ("ニドラン♀♀", "nidoranf"),
        ("カビゴン♂", "snorlax"),
    ] {
        assert_eq!(v.lookup_species(s), Some(id));
    }
    assert!(v.lookup_species("ニドラン").is_none());
    assert!(v.lookup_species("カビゴン♂♀").is_none());
    for dash in ['−', '－', '―', '‐', '–', '—', '-', 'ー'] {
        assert_eq!(v.lookup_species(&format!(" サンダ{dash}○")), Some("zapdos"));
    }
    for (s, id) in [
        ("１０まんボルト", "thunderbolt"),
        ("テクスチャー２", "conversion2"),
        ("めざめるパワー", "hiddenpower"),
        ("オウム返し", "mirrormove"),
    ] {
        assert_eq!(v.lookup_move(s), Some(id));
    }
    for (s, id, code) in [
        ("はながらボール", "mail", 159),
        ("にがいきのみ", "bitterberry", 84),
        ("こおったきのみ", "iceberry", 81),
        ("まぼろしメール", "miragemail", 190),
        ("コンペボール", "sportball", 178),
    ] {
        assert_eq!(v.lookup_item(s), Some(id));
        assert_eq!(pdinput_item_code(id), Some(code));
    }
    assert_eq!(v.lookup_stat("命中率"), Some("accuracy"));
    assert_eq!(v.lookup_type("鋼"), Some("Steel"));
    assert_eq!(norm_trainer_compare(" Ａ−１&nbsp;  はの "), "A−1 はの");
}

#[test]
fn recovery_and_select_acceptance_depend_on_form_state_and_visible_labels() {
    let bare="<select name=MOVE><option value=W1>はねる［１６］<option value=W2>ねむる［０］<option value=C1>カビゴン［０／２６６］<option value=C2>ミュウ［２３／２０６］●<option value=A>たたかう<option value=XYZ>?</select>";
    assert_eq!(page(bare), PageState::Unknown);
    let html = format!("<input name=NOW value=''>{bare}");
    let PageState::BattleTurn(f) = page(&html) else {
        panic!("recover turn zero")
    };
    assert!(f.has_now_input && f.now_token.is_empty());
    assert_eq!(f.recovered_from.as_deref(), Some("form_select_recovery"));
    assert_eq!(
        f.playable_options()
            .iter()
            .map(|o| o.value.as_str())
            .collect::<Vec<_>>(),
        ["W1", "C2", "A"]
    );
    assert_eq!(f.options[2].status, OptionStatus::Explicit("fnt".into()));
    assert_eq!(f.options[3].status, OptionStatus::MaskedDot);
    let key = f.submit_key();
    assert!(verify_battle_post_accepted(
        &page(&html.replace("１６", "１５")),
        &key
    ));
    assert!(!verify_battle_post_accepted(&PageState::Unknown, &key));
    assert_eq!(
        verify_select_post_outcome(&PageState::RedirectOther {
            location: "next.cgi".into()
        }),
        SelectPostOutcome::FollowRedirect
    );
    assert_eq!(
        verify_select_post_outcome(&PageState::SelectDone),
        SelectPostOutcome::Accepted
    );
    let err = page("<h1> eRrOr! </h1> A&amp;B <hr>hidden <font color=black>DRAW!</font>");
    assert_eq!(
        err,
        PageState::ServerError {
            message: "A&B".into()
        }
    );
    assert_eq!(
        verify_select_post_outcome(&err),
        SelectPostOutcome::Rejected
    );
}

#[test]
fn comments_do_not_change_any_capture_including_the_two_companion_parsers() {
    let noise="<!-- </form><input name=ACTION value=ENTORY><option value=W9>fake</select><h1>ERROR!</h1><hr><font color=black>DRAW!</font><p>fake event</p><tr><td>noise -->";
    let dir = fixture_path("01_entry_empty").parent().unwrap().to_owned();
    let mut count = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "html") {
            continue;
        }
        count += 1;
        let html = std::fs::read_to_string(&path).unwrap();
        // Only insert at real element boundaries, never inside the source's own comments.
        let mutated = format!(
            "{noise}{}<!-- <hr><font color=black>DRAW!</font>",
            html.replace("</head>", &format!("{noise}</head>"))
                .replace("</body>", &format!("{noise}</body>"))
        );
        assert_eq!(page(&html), page(&mutated), "{}", path.display());
        assert_eq!(
            resolve_outcome(&html, "DRAW", None),
            resolve_outcome(&mutated, "DRAW", None)
        );
        let name = path.file_name().unwrap().to_str().unwrap();
        if name.contains("_llog_") {
            let decode = |s| decode_llog(s, None, &Default::default(), Vocab::shared()).unwrap();
            assert_eq!(decode(&html), decode(&mutated), "{name}");
        }
        if name.starts_with("05_") {
            assert_eq!(
                decode_preview(&html, Vocab::shared()),
                decode_preview(&mutated, Vocab::shared())
            );
        }
        if name.starts_with("08_") {
            assert_eq!(
                decode_pdat(&html, Vocab::shared()),
                decode_pdat(&mutated, Vocab::shared())
            );
        }
    }
    assert_eq!(count, 15);
}
