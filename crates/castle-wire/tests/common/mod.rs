#![allow(dead_code)] // Each integration binary uses a different subset of the fixtures.

use castle_wire::{decode_page, HttpWire, PageState, RoomContext, RoomUrl, Vocab};
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

pub const ROOM: &str = "http://castle.invalid/PBS/_/K/PS.cgi";

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn context() -> RoomContext {
    RoomContext {
        room_url: RoomUrl::parse(ROOM).unwrap(),
        trainer_name: "A&B".into(),
        password: "+".into(),
    }
}

pub fn page(html: &str) -> PageState {
    decode_page(
        &HttpWire::ok_html(html),
        &context().room_url,
        Vocab::shared(),
    )
}

pub fn fixture_path(name: &str) -> PathBuf {
    root()
        .join("crates/bot-cli/tests/fixtures/castle_live_v1")
        .join(format!("{name}.html"))
}

pub fn fixture(name: &str) -> String {
    fs::read_to_string(fixture_path(name)).unwrap()
}

pub fn cli(args: &[&str], stdin: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_castle-wire"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(stdin).unwrap();
    child.wait_with_output().unwrap()
}

pub fn stdout(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

pub fn cli_json(args: &[&str], input: &[u8]) -> Value {
    let s = stdout(cli(args, input));
    assert_eq!(s.lines().count(), 1, "expected one JSON record");
    serde_json::from_str(&s).unwrap()
}
