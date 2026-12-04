// SPDX-License-Identifier: GPL-2.0-or-later
//! Lazy server start, readiness, recovery and the safe fallback, against a
//! recording backend and a fake server. No hardware, no OpenRGB.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sidewinder_backend::{BackendError, Call, RecordingBackend};
use sidewinder_core::Rgb;
use sidewinder_engine::Value;
use sidewinder_ipc::{OverridesWire, Request, Response, SettingsWire};
use sidewinder_profiles::Collection;
use sidewinderd::{Daemon, Options, Persistence, Presence, Recovery, ServerControl};

#[derive(Clone, Default)]
struct FakeServer {
    log: Arc<Mutex<Vec<String>>>,
}

impl FakeServer {
    fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
    fn count(&self, prefix: &str) -> usize {
        self.log().iter().filter(|l| l.starts_with(prefix)).count()
    }
}

impl ServerControl for FakeServer {
    fn ensure_running(&self) {
        self.log.lock().unwrap().push("ensure".to_owned());
    }
    fn stop(&self) {
        self.log.lock().unwrap().push("stop".to_owned());
    }
    fn restart(&self, reason: &str) {
        self.log.lock().unwrap().push(format!("restart: {reason}"));
    }
}

fn quick() -> Recovery {
    Recovery {
        attempts: 3,
        retry: Duration::from_millis(5),
        restart_every: 4,
        fallback_attempts: 2,
        fallback_retry: Duration::from_millis(5),
        ready_timeout: Duration::from_millis(30),
        ready_poll: Duration::from_millis(5),
        check_every_ticks: 2,
    }
}

fn setup(recovery: Recovery) -> (Daemon, RecordingBackend, FakeServer) {
    let rec = RecordingBackend::new();
    let server = FakeServer::default();
    let daemon = Daemon::new(
        &sidewinder_devices::builtin()[0],
        Box::new(rec.clone()),
        Collection::seeded(),
        Persistence::Memory,
        Options {
            frame_interval: Duration::from_millis(5),
            presence: Presence::Usb("/nonexistent".into()), // status must not consume injected failures
            recovery,
        },
    )
    .with_server(Arc::new(server.clone()));
    (daemon, rec, server)
}

fn settings(effect: &str, brightness: u8) -> SettingsWire {
    SettingsWire {
        effect: effect.to_owned(),
        brightness,
        params: BTreeMap::new(),
    }
}

fn apply(daemon: &Daemon, effect: &str) -> Response {
    daemon.handle(Request::Apply {
        settings: settings(effect, 80),
        overrides: OverridesWire::default(),
    })
}

fn lighting(rec: &RecordingBackend) -> Vec<Call> {
    rec.recorded()
        .into_iter()
        .filter(|c| !matches!(c, Call::Detect))
        .collect()
}

fn streaming(daemon: &Daemon) -> Option<String> {
    match daemon.handle(Request::Status) {
        Response::Status(s) => s.streaming,
        other => panic!("{other:?}"),
    }
}

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "timed out: {what}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn the_server_is_started_only_when_frames_are_about_to_be_sent() {
    let (daemon, rec, server) = setup(quick());
    assert!(server.log().is_empty(), "construction starts nothing");

    apply(&daemon, "static");
    assert_eq!(
        server.log(),
        ["stop"],
        "a firmware effect never starts the server"
    );
    assert!(matches!(lighting(&rec)[0], Call::ApplyFirmware(_)));

    apply(&daemon, "rainbow-vertical");
    assert_eq!(server.log(), ["stop", "ensure"]);
    let first_frame = rec
        .recorded()
        .iter()
        .position(|c| matches!(c, Call::SendFrame(_)))
        .unwrap();
    assert!(
        matches!(rec.recorded()[first_frame - 1], Call::Detect),
        "the keyboard is seen by the server before the first frame"
    );

    apply(&daemon, "static");
    assert_eq!(
        server.log(),
        ["stop", "ensure", "stop"],
        "a firmware effect releases the server"
    );
}

#[test]
fn a_server_that_never_sees_the_keyboard_fails_the_apply_before_any_frame() {
    let (daemon, rec, _server) = setup(quick());
    rec.set_connected(false);
    let response = apply(&daemon, "rainbow-vertical");
    let Response::Error { message, .. } = response else {
        panic!("expected an error")
    };
    assert!(message.contains("did not see the keyboard"), "{message}");
    assert!(lighting(&rec).is_empty(), "no frame was sent");
    assert!(streaming(&daemon).is_none());
}

#[test]
fn a_server_that_needs_a_moment_is_waited_for() {
    let (daemon, rec, _server) = setup(Recovery {
        ready_timeout: Duration::from_secs(3),
        ..quick()
    });
    rec.set_connected(false);
    let later = rec.clone();
    let opener = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(60));
        later.set_connected(true);
    });
    assert!(matches!(
        apply(&daemon, "rainbow-vertical"),
        Response::Applied { .. }
    ));
    opener.join().unwrap();
    daemon.shutdown();
}

#[test]
fn a_dead_stream_is_restarted_by_the_next_tick() {
    let (daemon, rec, server) = setup(quick());
    apply(&daemon, "rainbow-vertical");
    wait_for("frames", || lighting(&rec).len() >= 2);
    rec.fail_next(BackendError::Io("usb went away".to_owned()));
    wait_for("the stream to die", || streaming(&daemon).is_none());

    daemon.tick();
    assert_eq!(server.count("restart"), 1, "{:?}", server.log());
    assert_eq!(
        streaming(&daemon).as_deref(),
        Some("rainbow-vertical"),
        "back on the keyboard"
    );
    let before = lighting(&rec).len();
    wait_for("frames again", || lighting(&rec).len() > before + 1);
    daemon.shutdown();
}

#[test]
fn when_resuming_keeps_failing_a_plain_visible_colour_is_applied() {
    let (daemon, rec, _server) = setup(Recovery {
        attempts: 2,
        ready_timeout: Duration::ZERO,
        ..quick()
    });
    apply(&daemon, "direct");
    // Each resume attempt looks once and fails; the fallback is a firmware
    // command, which needs no look.
    for _ in 0..2 {
        rec.fail_next(BackendError::NotFound("gone".to_owned()));
    }
    daemon.recover("test");

    let Some(Call::ApplyFirmware(sent)) = lighting(&rec).last().cloned() else {
        panic!(
            "the last command must be the fallback: {:?}",
            lighting(&rec)
        );
    };
    assert_eq!((sent.effect.as_str(), sent.brightness), ("static", 80));
    let colour = sent.params.value(&sent.effect.effect().params()[0]);
    assert_eq!(colour, Value::Colour(Rgb::new(0x00, 0xAA, 0xFF)));
}

#[test]
fn a_server_that_came_up_blind_is_restarted_again_during_one_recovery() {
    // The OpenRGB server only scans for devices while it starts, so the
    // restart at the top of a recovery can come up seeing no keyboard at all
    // -- a suspend that lands on it is enough. Retrying the apply against that
    // server can never work, and `tick` leaves a running recovery alone, so
    // the recovery has to restart the server itself.
    let (daemon, rec, server) = setup(Recovery {
        attempts: 7,
        restart_every: 2,
        ready_timeout: Duration::ZERO,
        ..quick()
    });
    apply(&daemon, "direct");
    rec.set_connected(false);
    daemon.recover("resumed from sleep");

    assert!(
        server.count("restart") >= 3,
        "one restart at the top and one every 2 failed tries: {:?}",
        server.log()
    );
}

#[test]
fn someone_else_applying_during_recovery_cancels_it() {
    let (daemon, rec, _server) = setup(Recovery {
        retry: Duration::from_millis(300),
        ..quick()
    });
    let daemon = Arc::new(daemon);
    apply(&daemon, "direct");
    let recovering = {
        let daemon = Arc::clone(&daemon);
        std::thread::spawn(move || daemon.recover("test"))
    };
    std::thread::sleep(Duration::from_millis(60));
    assert!(matches!(apply(&daemon, "wave"), Response::Applied { .. }));
    recovering.join().unwrap();

    let calls = lighting(&rec);
    assert!(
        matches!(calls.last(), Some(Call::ApplyFirmware(s)) if s.effect.as_str() == "wave"),
        "{calls:?}"
    );
    assert_eq!(
        calls
            .iter()
            .filter(|c| matches!(c, Call::SendFrame(_)))
            .count(),
        1,
        "only the original frame"
    );
}

#[test]
fn a_firmware_effect_needs_no_recovery_and_the_server_is_left_alone() {
    let (daemon, rec, server) = setup(quick());
    apply(&daemon, "static");
    let before = rec.recorded().len();
    daemon.recover("resumed from sleep");
    assert_eq!(server.count("restart"), 0);
    assert_eq!(rec.recorded().len(), before, "nothing was sent");
}

#[test]
fn two_missed_checks_in_a_row_restart_the_server_but_one_does_not() {
    let (daemon, rec, server) = setup(Recovery {
        attempts: 1,
        ..quick()
    });
    // A picture that is sent once and not animated, so no stream dies first.
    apply(&daemon, "direct");

    rec.set_connected(false);
    daemon.tick();
    daemon.tick(); // check 1: miss
    assert_eq!(server.count("restart"), 0);
    rec.set_connected(true);
    daemon.tick();
    daemon.tick(); // check 2: seen, the count starts over
    rec.set_connected(false);
    daemon.tick();
    daemon.tick(); // miss 1
    assert_eq!(server.count("restart"), 0, "a single miss is tolerated");
    daemon.tick();
    daemon.tick(); // miss 2
    assert_eq!(server.count("restart"), 1, "{:?}", server.log());
}

#[test]
fn status_reads_the_usb_list_and_never_asks_the_backend() {
    let dir = tempfile::tempdir().unwrap();
    let rec = RecordingBackend::new();
    let daemon = Daemon::new(
        &sidewinder_devices::builtin()[0],
        Box::new(rec.clone()),
        Collection::seeded(),
        Persistence::Memory,
        Options {
            presence: Presence::Usb(dir.path().to_owned()),
            ..Options::default()
        },
    );
    let connected = |daemon: &Daemon| match daemon.handle(Request::Status) {
        Response::Status(s) => s.device.unwrap().connected,
        other => panic!("{other:?}"),
    };
    assert!(!connected(&daemon));
    let usb = dir.path().join("3-1.2");
    std::fs::create_dir_all(&usb).unwrap();
    std::fs::write(usb.join("idVendor"), "1532\n").unwrap();
    std::fs::write(usb.join("idProduct"), "02b3\n").unwrap();
    assert!(connected(&daemon));
    assert!(rec.recorded().is_empty(), "looking must not touch OpenRGB");
}

#[test]
fn a_refused_request_does_not_cancel_a_recovery() {
    let (daemon, rec, _server) = setup(Recovery {
        retry: Duration::from_millis(300),
        ..quick()
    });
    let daemon = Arc::new(daemon);
    apply(&daemon, "direct");
    let recovering = {
        let daemon = Arc::clone(&daemon);
        std::thread::spawn(move || daemon.recover("test"))
    };
    std::thread::sleep(Duration::from_millis(60));
    // Too dim: refused, changes nothing.
    let refused = daemon.handle(Request::Apply {
        settings: settings("static", 20),
        overrides: OverridesWire::default(),
    });
    assert!(matches!(refused, Response::Error { .. }));
    recovering.join().unwrap();

    let frames = lighting(&rec)
        .iter()
        .filter(|c| matches!(c, Call::SendFrame(_)))
        .count();
    assert_eq!(frames, 2, "the picture was put back after the refusal");
}

#[test]
fn a_recovery_gives_up_when_the_daemon_stops_instead_of_holding_it_up() {
    let (daemon, _rec, _server) = setup(Recovery {
        attempts: 20,
        retry: Duration::from_secs(30),
        ..quick()
    });
    let daemon = Arc::new(daemon);
    apply(&daemon, "direct");
    let recovering = {
        let daemon = Arc::clone(&daemon);
        std::thread::spawn(move || daemon.recover("test"))
    };
    std::thread::sleep(Duration::from_millis(60));
    let asked = Instant::now();
    daemon.request_stop();
    recovering.join().unwrap();
    assert!(
        asked.elapsed() < Duration::from_secs(2),
        "{:?}",
        asked.elapsed()
    );
}

#[test]
fn listing_profiles_does_not_wait_for_a_recovery_that_is_looking_for_the_keyboard() {
    let (daemon, rec, _server) = setup(Recovery {
        ready_timeout: Duration::from_millis(800),
        ..quick()
    });
    let daemon = Arc::new(daemon);
    apply(&daemon, "direct");
    rec.set_connected(false);
    let recovering = {
        let daemon = Arc::clone(&daemon);
        std::thread::spawn(move || daemon.recover("test"))
    };
    std::thread::sleep(Duration::from_millis(100));
    let asked = Instant::now();
    let answer = daemon.handle(Request::Profiles);
    assert!(matches!(answer, Response::Profiles { .. }));
    assert!(
        asked.elapsed() < Duration::from_millis(300),
        "{:?}",
        asked.elapsed()
    );
    daemon.request_stop();
    recovering.join().unwrap();
}

#[test]
fn deleting_the_active_profile_clears_it_from_the_status() {
    let (daemon, _rec, _server) = setup(quick());
    daemon.handle(Request::ApplyProfile {
        profile: "daily".to_owned(),
    });
    let active = |daemon: &Daemon| match daemon.handle(Request::Status) {
        Response::Status(s) => s.active_profile,
        other => panic!("{other:?}"),
    };
    assert_eq!(active(&daemon).as_deref(), Some("daily"));
    assert_eq!(
        daemon.handle(Request::DeleteProfile {
            profile: "daily".to_owned()
        }),
        Response::Done
    );
    assert_eq!(active(&daemon), None);
}
