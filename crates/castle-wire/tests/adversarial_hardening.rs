use castle_wire::{decode_page, structural_fingerprint, HttpWire, PageState, RoomUrl, Vocab};

fn fingerprint(html: &str) -> String {
    structural_fingerprint(&HttpWire::ok_html(html), &RoomUrl::parse("http://castle.invalid/PBS/_/K/PS.cgi").unwrap(), Vocab::shared())
}

#[test]
fn fingerprint_does_not_leak_dynamic_submit_values() {
    let a = "<form><input type=submit name=go value='Alice secret 100'></form>";
    let b = "<form><input type=submit name=go value='Bob secret 200'></form>";
    let fp = fingerprint(a);
    assert!(!fp.contains("Alice"), "fingerprint leaks a name: {fp}");
    assert_eq!(fp, fingerprint(b), "dynamic control labels changed the structural fingerprint");
}

#[test]
fn refresh_button_value_is_recognized() {
    let html = "<meta http-equiv=refresh content='5'><p>使用ポケモン選択</p><form><button type=submit value='更新'></button></form>";
    let page = decode_page(&HttpWire::ok_html(html), &RoomUrl::parse("http://castle.invalid/PBS/_/K/PS.cgi").unwrap(), Vocab::shared());
    assert_eq!(page, PageState::WaitingSelect);
}
