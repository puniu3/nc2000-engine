//! Exercise notice cleanup against a loopback HTTP endpoint with controlled response order.

use nc2000_bot_cli::discord::BusyNoticeTracker;
use nc2000_bot_cli::runtime::ServiceControl;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::thread;
use std::time::{Duration, Instant};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(3);
const POLL_INTERVAL: Duration = Duration::from_millis(5);
const CHANNEL: &str = "/api/v10/channels/123/messages";
const REFUGE: &str = "https://refuge.invalid/";

struct Request {
    stream: TcpStream,
    method: String,
    path: String,
    body: Option<Value>,
}

impl Request {
    fn read(stream: TcpStream) -> Self {
        stream.set_read_timeout(Some(REQUEST_TIMEOUT)).unwrap();
        stream.set_write_timeout(Some(REQUEST_TIMEOUT)).unwrap();
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let mut parts = line.split_whitespace();
        let method = parts.next().expect("HTTP method").to_owned();
        let path = parts.next().expect("request target").to_owned();
        let mut length = 0;
        loop {
            line.clear();
            assert_ne!(
                reader.read_line(&mut line).unwrap(),
                0,
                "incomplete headers"
            );
            if line == "\r\n" {
                break;
            }
            let (name, value) = line.split_once(':').expect("HTTP header");
            if name.eq_ignore_ascii_case("Content-Length") {
                length = value.trim().parse().unwrap();
            }
        }
        let mut buffer = vec![0; length];
        reader.read_exact(&mut buffer).unwrap();
        let body = (length != 0).then(|| serde_json::from_slice(&buffer).unwrap());
        Self {
            stream: reader.into_inner(),
            method,
            path,
            body,
        }
    }

    fn respond(mut self, status: &str, body: &str) {
        write!(
            self.stream,
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
    }

    fn assert_notice_post(&self) -> &Value {
        assert_eq!(
            (self.method.as_str(), self.path.as_str()),
            ("POST", CHANNEL)
        );
        let body = self.body.as_ref().expect("notice JSON");
        assert_eq!(body["flags"], json!(4096));
        assert_eq!(body["allowed_mentions"]["parse"], json!([]));
        assert!(body.get("message_reference").is_none());
        assert!(body["content"].as_str().unwrap().contains(REFUGE));
        body
    }

    fn assert_notice_delete(&self, id: &str) {
        assert_eq!(self.method, "DELETE");
        assert_eq!(self.path, format!("{CHANNEL}/{id}"));
    }
}

struct NoticeFixture {
    listener: TcpListener,
    control: ServiceControl,
    inflight: Arc<AtomicUsize>,
}

impl NoticeFixture {
    fn new() -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        Self {
            listener,
            control: ServiceControl::new(),
            inflight: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn tracker(&self) -> BusyNoticeTracker {
        BusyNoticeTracker::with_api_base(
            format!("http://{}/api/v10", self.listener.local_addr().unwrap()),
            "test-token".into(),
            "123".into(),
            REFUGE.into(),
            self.control.clone(),
            Arc::clone(&self.inflight),
        )
    }

    fn next_request(&self, expected: &str) -> Request {
        let deadline = Instant::now() + REQUEST_TIMEOUT;
        loop {
            match self.listener.accept() {
                Ok((stream, _)) => return Request::read(stream),
                Err(err) if err.kind() == ErrorKind::WouldBlock && Instant::now() < deadline => {
                    thread::sleep(POLL_INTERVAL);
                }
                Err(err) if err.kind() == ErrorKind::WouldBlock => {
                    panic!("timed out waiting for {expected}");
                }
                Err(err) => panic!("accepting {expected}: {err}"),
            }
        }
    }

    fn wait_until_idle(&self) {
        let deadline = Instant::now() + REQUEST_TIMEOUT;
        while self.inflight.load(Ordering::SeqCst) != 0 {
            assert!(Instant::now() < deadline, "notice workers did not finish");
            thread::sleep(POLL_INTERVAL);
        }
    }

    fn assert_no_queued_request(&self) {
        match self.listener.accept() {
            Err(err) if err.kind() == ErrorKind::WouldBlock => {}
            Err(err) => panic!("checking for extra requests: {err}"),
            Ok((stream, _)) => {
                let request = Request::read(stream);
                panic!("unexpected {} {}", request.method, request.path);
            }
        }
    }
}

#[test]
fn shutdown_while_post_is_pending_deletes_the_late_message_once() {
    let fixture = NoticeFixture::new();
    let tracker = fixture.tracker();

    tracker.on_match_start();
    let post = fixture.next_request("silent notice POST");
    post.assert_notice_post();
    tracker.on_match_start();
    fixture.control.request_shutdown();
    tracker.finish();
    tracker.finish();

    post.respond("200 OK", r#"{"id":"9001"}"#);
    let delete = fixture.next_request("cleanup of the late notice");
    delete.assert_notice_delete("9001");
    delete.respond("404 Not Found", "{}");
    fixture.wait_until_idle();
    fixture.assert_no_queued_request();
}

#[test]
fn finished_match_still_deletes_its_notice_when_all_worker_slots_are_full() {
    let fixture = NoticeFixture::new();
    let finished_match = fixture.tracker();
    finished_match.on_match_start();
    let post = fixture.next_request("original notice POST");
    post.assert_notice_post();
    post.respond("200 OK", r#"{"id":"9001"}"#);
    fixture.wait_until_idle();

    // Hold four POSTs open to saturate the shared worker limit before requesting cleanup.
    let other_matches: Vec<_> = (0..4).map(|_| fixture.tracker()).collect();
    let pending: Vec<_> = other_matches
        .iter()
        .map(|tracker| {
            tracker.on_match_start();
            let post = fixture.next_request("POST holding a worker slot");
            post.assert_notice_post();
            post
        })
        .collect();
    assert_eq!(fixture.inflight.load(Ordering::SeqCst), pending.len());

    finished_match.finish();
    for post in pending {
        post.respond("403 Forbidden", "{}");
    }

    let delete = fixture.next_request("DELETE for message 9001 after worker slots free up");
    delete.assert_notice_delete("9001");
    delete.respond("204 No Content", "");
    fixture.wait_until_idle();
    fixture.assert_no_queued_request();
}

#[test]
fn retry_after_lost_create_response_does_not_orphan_the_original_notice() {
    let fixture = NoticeFixture::new();
    let tracker = fixture.tracker();
    tracker.on_match_start();

    let first = fixture.next_request("initial notice POST");
    let original = first.assert_notice_post().clone();
    let mut live_messages = vec!["9001"];
    // Commit the create, then lose the connection before returning its ID.
    drop(first);

    let retry = fixture.next_request("retry after the lost POST response");
    let retry_body = retry.assert_notice_post();
    // Model Discord's create deduplication when a retry enforces the same nonce.
    let duplicate_suppressed = retry_body["enforce_nonce"] == true
        && original.get("nonce").is_some_and(|nonce| !nonce.is_null())
        && original["nonce"] == retry_body["nonce"];
    let returned_id = if duplicate_suppressed {
        "9001"
    } else {
        live_messages.push("9002");
        "9002"
    };
    tracker.finish();
    retry.respond("200 OK", &json!({ "id": returned_id }).to_string());

    let delete = fixture.next_request("cleanup after the POST retry");
    delete.assert_notice_delete(returned_id);
    live_messages.retain(|id| *id != returned_id);
    delete.respond("204 No Content", "");
    fixture.wait_until_idle();
    fixture.assert_no_queued_request();
    assert!(
        live_messages.is_empty(),
        "notices left in the channel after the match: {live_messages:?}"
    );
}
