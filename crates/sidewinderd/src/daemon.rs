// SPDX-License-Identifier: GPL-2.0-or-later
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use sidewinder_backend::{Backend, BackendError};
use sidewinder_core::{DeviceDef, Rgb};
use sidewinder_engine::{
    EffectId, Frame, Kind, Layout, Overrides, Settings, Value, check, compose, is_dark,
};
use sidewinder_ipc::{
    DeviceStatus, ErrorCode, OverridesWire, ProfileWire, Request, Response, SettingsWire,
    StatusWire, VERSION,
};
use sidewinder_profiles::{Collection, Profile, Store, StoreError};

/// How the daemon finds out whether the keyboard is there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Presence {
    /// Ask the backend. Right for a backend that cannot disturb the keyboard.
    Backend,
    /// Read the kernel's USB device list in this directory. Starting OpenRGB
    /// just to look can reset the keyboard's lighting, so a status request must
    /// not do it.
    Usb(PathBuf),
}

impl ServerControl for sidewinder_backend::OpenRgbServer {
    fn ensure_running(&self) {
        Self::ensure_running(self);
    }
    fn stop(&self) {
        Self::stop(self);
    }
    fn restart(&self, reason: &str) {
        Self::restart(self, reason);
    }
}

/// How long the daemon keeps trying to bring a stream back, and how often it
/// checks. The defaults are those of the Node daemon, which were tuned after
/// real incidents: a freshly started OpenRGB server needs seconds to detect the
/// keyboard and sometimes comes up seeing nothing.
#[derive(Debug, Clone, Copy)]
pub struct Recovery {
    /// Tries to resume a stream after the OpenRGB server restarted.
    pub attempts: u32,
    /// Wait before each of those tries.
    pub retry: Duration,
    /// Restart the OpenRGB server again after this many failed tries, because
    /// one restart is not always enough (see [`Daemon::recover`]).
    pub restart_every: u32,
    /// Tries of the last resort, a plain static colour, if resuming failed.
    pub fallback_attempts: u32,
    /// Wait between those tries.
    pub fallback_retry: Duration,
    /// How long a request that needs the OpenRGB server waits for it to see the
    /// keyboard.
    pub ready_timeout: Duration,
    /// How often it looks while waiting.
    pub ready_poll: Duration,
    /// A device-visibility check runs every this many [`Daemon::tick`]s.
    pub check_every_ticks: u32,
}

impl Default for Recovery {
    fn default() -> Self {
        Self {
            attempts: 20,
            retry: Duration::from_millis(1500),
            restart_every: 4,
            fallback_attempts: 5,
            fallback_retry: Duration::from_secs(2),
            ready_timeout: Duration::from_secs(15),
            ready_poll: Duration::from_millis(500),
            check_every_ticks: 60,
        }
    }
}

/// Tunables that tests and packaging may change.
#[derive(Debug, Clone)]
pub struct Options {
    /// Time between frames of a software effect. About 14 frames a second keeps
    /// the USB bus and the CPU quiet, which is what the Node daemon did.
    pub frame_interval: Duration,
    /// How presence is determined.
    pub presence: Presence,
    /// Recovery timings.
    pub recovery: Recovery,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            frame_interval: Duration::from_millis(70),
            presence: Presence::Backend,
            recovery: Recovery::default(),
        }
    }
}

/// The process that frames travel through, as the daemon needs to steer it.
/// It must start nothing until [`ensure_running`](Self::ensure_running):
/// starting OpenRGB can reset the keyboard's lighting.
pub trait ServerControl: Send + Sync {
    /// Start the server if it is not running.
    fn ensure_running(&self);
    /// Stop the server and stay stopped until the next `ensure_running`.
    fn stop(&self);
    /// Start a fresh server, for a stale one. A no-op while stopped.
    fn restart(&self, reason: &str);
}

/// Where profile changes go.
#[derive(Debug)]
pub enum Persistence {
    /// Nowhere; changes last until the daemon stops.
    Memory,
    /// A profile file.
    Disk(Store),
    /// The profile file exists but cannot be read. The built-in profiles can be
    /// applied, but nothing is written, so the file stays recoverable.
    Locked(String),
}

impl Persistence {
    /// Open the profile store. A missing file starts from the legacy store of
    /// the Node app when there is one, else from the built-in profiles; nothing
    /// is written until a profile changes.
    #[must_use]
    pub fn open(store: Store, legacy: Option<&Path>) -> (Self, Collection) {
        match store.load() {
            Ok(collection) => {
                let imported = if store.path().exists() {
                    None
                } else {
                    legacy.and_then(|path| sidewinder_profiles::import_legacy(path).ok())
                };
                (Self::Disk(store), imported.unwrap_or(collection))
            }
            Err(error) => {
                let reason = error.to_string();
                eprintln!(
                    "sidewinderd: {reason}; using the built-in profiles and leaving the file alone"
                );
                (Self::Locked(reason), Collection::seeded())
            }
        }
    }

    fn save(&self, collection: &Collection) -> Result<(), StoreError> {
        match self {
            Self::Memory => Ok(()),
            Self::Disk(store) => store.save(collection),
            Self::Locked(reason) => Err(StoreError::Invalid(format!(
                "the profile file is damaged and was left untouched: {reason}"
            ))),
        }
    }
}

/// What status reports; readable while an apply is in flight.
#[derive(Default)]
struct Shared {
    /// A stream died on a backend error and has not been recovered yet.
    stream_failed: bool,
    applied: Option<SettingsWire>,
    active_profile: Option<String>,
    streaming: Option<String>,
    connected: bool,
}

/// State touched by one request at a time.
struct Ops {
    runner: Option<Runner>,
    /// Bumped by every client request that changes the lighting, so a recovery
    /// in progress can tell that someone else took over.
    generation: u64,
    /// What to put back if the stream has to be restarted.
    resume: Option<Resume>,
}

/// The saved profiles, under their own lock so listing and editing them never
/// waits for a recovery that holds [`Ops`].
struct Library {
    profiles: Collection,
    persistence: Persistence,
}

/// A streamed picture that recovery may have to restore.
#[derive(Clone)]
struct Resume {
    settings: Settings,
    overrides: Overrides,
    profile: Option<String>,
}

/// Counts for [`Daemon::tick`].
#[derive(Default)]
struct Ticks {
    count: u32,
    misses: u32,
}

/// The daemon: one keyboard, one backend.
pub struct Daemon {
    device: &'static DeviceDef,
    layout: Arc<Layout>,
    backend: Arc<Mutex<Box<dyn Backend>>>,
    shared: Arc<Mutex<Shared>>,
    ops: Mutex<Ops>,
    library: Mutex<Library>,
    options: Options,
    /// Set when the daemon is shutting down: waits end and recoveries give up.
    stopping: AtomicBool,
    server: Option<Arc<dyn ServerControl>>,
    recovering: AtomicBool,
    ticks: Mutex<Ticks>,
}

impl Daemon {
    /// A daemon for `device`. Makes no backend call: nothing is sent to the
    /// keyboard until a request asks.
    #[must_use]
    pub fn new(
        device: &'static DeviceDef,
        backend: Box<dyn Backend>,
        profiles: Collection,
        persistence: Persistence,
        options: Options,
    ) -> Self {
        Self {
            device,
            layout: Arc::new(Layout::from_device(device)),
            backend: Arc::new(Mutex::new(backend)),
            shared: Arc::new(Mutex::new(Shared::default())),
            library: Mutex::new(Library {
                profiles,
                persistence,
            }),
            stopping: AtomicBool::new(false),
            ops: Mutex::new(Ops {
                runner: None,
                generation: 0,
                resume: None,
            }),
            options,
            server: None,
            recovering: AtomicBool::new(false),
            ticks: Mutex::new(Ticks::default()),
        }
    }

    /// Steer this OpenRGB server: start it when frames are about to be sent,
    /// stop it when a firmware effect takes over, restart it when it goes stale.
    #[must_use]
    pub fn with_server(mut self, server: Arc<dyn ServerControl>) -> Self {
        self.server = Some(server);
        self
    }

    /// Tell waiting recoveries and apply requests to give up. Call it before
    /// waiting for threads that may be inside [`recover`](Self::recover).
    pub fn request_stop(&self) {
        self.stopping.store(true, Ordering::Release);
    }

    /// Sleep for `duration`, in short slices. False if the daemon is stopping.
    fn nap(&self, duration: Duration) -> bool {
        let end = Instant::now() + duration;
        loop {
            if self.stopping.load(Ordering::Acquire) {
                return false;
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return true;
            }
            thread::sleep(left.min(Duration::from_millis(25)));
        }
    }

    /// Stop streaming. The keyboard keeps showing the last frame.
    pub fn shutdown(&self) {
        self.request_stop();
        if let Some(runner) = lock(&self.ops).runner.take() {
            runner.stop();
        }
        lock(&self.shared).streaming = None;
    }

    /// Answer one request.
    pub fn handle(&self, request: Request) -> Response {
        match request {
            Request::Status => Response::Status(self.status()),
            Request::Apply {
                settings,
                overrides,
            } => {
                let mut ops = lock(&self.ops);
                let applied = parse(&settings, &overrides).and_then(|(settings, overrides)| {
                    self.apply(&mut ops, &settings, &overrides, None)
                });
                match applied {
                    Ok(effect) => Response::Applied { effect },
                    Err(failure) => failure.into(),
                }
            }
            Request::Profiles => {
                let library = lock(&self.library);
                Response::Profiles {
                    profiles: library.profiles.to_wire(),
                    active: library.profiles.active.clone(),
                }
            }
            Request::ApplyProfile { profile } => {
                let mut ops = lock(&self.ops);
                self.apply_profile(&mut ops, &profile)
                    .map_or_else(Response::from, |effect| Response::Applied { effect })
            }
            Request::SaveProfile { profile } => {
                let mut library = lock(&self.library);
                change_profiles(&mut library, |collection| {
                    collection.upsert(parse_profile(&profile)?)
                })
            }
            Request::DeleteProfile { profile } => {
                let mut library = lock(&self.library);
                let response =
                    change_profiles(&mut library, |collection| collection.remove(&profile));
                if response == Response::Done {
                    let mut shared = lock(&self.shared);
                    if shared.active_profile.as_deref() == Some(profile.as_str()) {
                        shared.active_profile = None;
                    }
                }
                response
            }
        }
    }

    fn status(&self) -> StatusWire {
        let seen = match &self.options.presence {
            Presence::Usb(root) => Some(sidewinder_devices::is_connected(self.device, root)),
            // A read-only look at the backend, skipped while an apply holds it.
            Presence::Backend => match self.backend.try_lock() {
                Ok(mut backend) => Some(backend.detect(self.device).is_ok()),
                Err(_) => None,
            },
        };
        let mut shared = lock(&self.shared);
        if let Some(connected) = seen {
            shared.connected = connected;
        }
        StatusWire {
            version: VERSION,
            device: Some(DeviceStatus {
                id: self.device.id.clone(),
                name: self.device.name.clone(),
                connected: shared.connected,
            }),
            streaming: shared.streaming.clone(),
            last_applied: shared.applied.clone(),
            active_profile: shared.active_profile.clone(),
        }
    }

    fn apply_profile(&self, ops: &mut Ops, key: &str) -> Result<String, Failure> {
        let found = lock(&self.library).profiles.find(key).cloned();
        let profile = found.ok_or_else(|| {
            error(
                ErrorCode::NotFound,
                format!("There is no profile called \u{201c}{key}\u{201d}."),
            )
        })?;
        let effect = self.apply(
            ops,
            &profile.settings,
            &profile.overrides,
            Some(&profile.id),
        )?;
        let mut library = lock(&self.library);
        library.profiles.active = Some(profile.id.clone());
        if let Err(e) = library.persistence.save(&library.profiles) {
            // The keyboard already changed; losing the "active" marker is not worth failing for.
            eprintln!("sidewinderd: could not remember the active profile: {e}");
        }
        Ok(effect)
    }

    /// Check, then send. Returns the effect id now showing.
    fn apply(
        &self,
        ops: &mut Ops,
        settings: &Settings,
        overrides: &Overrides,
        profile: Option<&str>,
    ) -> Result<String, Failure> {
        check(settings, overrides).map_err(|v| error(ErrorCode::Safety, v.to_string()))?;
        let effect = settings.effect.effect();
        let streamed = effect.kind() == Kind::Software
            || effect.accepts_key_overrides()
            || (effect.accepts_underglow_overrides() && !overrides.underglow.is_empty());

        // A dark first frame is refused before anything changes.
        let first = if streamed {
            let full = compose(settings, overrides, &self.layout, 0.0);
            if is_dark(&full, &self.layout, settings.brightness) {
                return Err(error(
                    ErrorCode::Safety,
                    "These colours would leave the keyboard almost dark at this brightness."
                        .to_owned(),
                ));
            }
            Some(full.scaled(f32::from(settings.brightness) / 100.0))
        } else {
            None
        };

        // The request is valid and is about to change the lighting: anyone
        // recovering must notice. A refused request changes nothing and must not.
        ops.generation += 1;

        // The new command must not race a running stream.
        if let Some(runner) = ops.runner.take() {
            runner.stop();
            lock(&self.shared).streaming = None;
        }

        let sent = match &first {
            Some(frame) => self.server_ready().and_then(|()| {
                lock(&self.backend)
                    .send_frame(self.device, frame)
                    .map_err(|e| (e.to_string(), !matches!(e, BackendError::NotFound(_))))
            }),
            None => {
                // Nothing needs the server any more, and a stopped one cannot go stale.
                if let Some(server) = &self.server {
                    server.stop();
                }
                lock(&self.backend)
                    .apply_firmware(self.device, settings)
                    .map_err(|e| (e.to_string(), !matches!(e, BackendError::NotFound(_))))
            }
        };
        if let Err((message, still_there)) = sent {
            lock(&self.shared).connected = still_there;
            return Err(error(ErrorCode::Backend, message));
        }

        ops.resume = streamed.then(|| Resume {
            settings: settings.clone(),
            overrides: overrides.clone(),
            profile: profile.map(str::to_owned),
        });
        let mut shared = lock(&self.shared);
        shared.stream_failed = false;
        shared.connected = true;
        shared.applied = Some(SettingsWire::from_settings(settings));
        shared.active_profile = profile.map(str::to_owned);
        if streamed && effect.animated() {
            ops.runner = Some(Runner::start(
                Stream {
                    device: self.device,
                    layout: Arc::clone(&self.layout),
                    backend: Arc::clone(&self.backend),
                    shared: Arc::clone(&self.shared),
                    settings: settings.clone(),
                    overrides: overrides.clone(),
                },
                self.options.frame_interval,
            ));
            shared.streaming = Some(settings.effect.as_str().to_owned());
        }
        Ok(settings.effect.as_str().to_owned())
    }

    /// Make sure the OpenRGB server is running and sees the keyboard before a
    /// frame is sent. A fresh server needs a few seconds to detect devices.
    fn server_ready(&self) -> Result<(), (String, bool)> {
        let Some(server) = &self.server else {
            return Ok(());
        };
        server.ensure_running();
        let recovery = self.options.recovery;
        let deadline = Instant::now() + recovery.ready_timeout;
        loop {
            let seen = lock(&self.backend).detect(self.device);
            match seen {
                Ok(_) => return Ok(()),
                Err(e) if Instant::now() >= deadline => {
                    return Err((
                        format!(
                            "OpenRGB did not see the keyboard within {} seconds: {e}",
                            recovery.ready_timeout.as_secs()
                        ),
                        false,
                    ));
                }
                Err(_) if !self.nap(recovery.ready_poll) => {
                    return Err(("the daemon is shutting down".to_owned(), true));
                }
                Err(_) => {}
            }
        }
    }

    /// Bring the lighting back after something went stale: the stream died, the
    /// keyboard re-enumerated, or the system woke from sleep. Blocks until it
    /// has finished or someone else changed the lighting meanwhile. Does
    /// nothing while another recovery runs.
    ///
    /// Only a streamed picture needs this: a firmware effect lives in the
    /// keyboard, and every firmware command detects the keyboard afresh.
    ///
    /// The OpenRGB server is restarted at the start and then again every
    /// [`Recovery::restart_every`] failed tries: it scans for its devices only
    /// while starting, so a single restart can come up blind and leave the
    /// retries with nothing to talk to.
    pub fn recover(&self, reason: &str) {
        self.recover_with(reason, false);
    }

    /// [`recover`](Self::recover); with `only_if_failed` it does nothing unless a
    /// stream is marked as failed once the recovery has the lighting to itself,
    /// so a client that fixed things in between is not undone.
    fn recover_with(&self, reason: &str, only_if_failed: bool) {
        if self.recovering.swap(true, Ordering::AcqRel) {
            return;
        }
        let _done = Clear(&self.recovering);
        eprintln!("sidewinderd: recovering ({reason})");
        let recovery = self.options.recovery;
        let (mut generation, resume) = {
            let mut ops = lock(&self.ops);
            if only_if_failed && !lock(&self.shared).stream_failed {
                return;
            }
            if let Some(runner) = ops.runner.take() {
                runner.stop();
            }
            let mut shared = lock(&self.shared);
            shared.streaming = None;
            shared.stream_failed = false;
            (ops.generation, ops.resume.clone())
        };
        let Some(resume) = resume else { return };
        if let Some(server) = &self.server {
            server.restart(reason);
        }

        for attempt in 1..=recovery.attempts {
            if !self.nap(recovery.retry) {
                return;
            }
            // OpenRGB looks for its devices once, when it starts. A restart
            // that raced the keyboard going away -- a suspend is enough --
            // comes up seeing nothing, and then no number of applies can
            // succeed. `tick`'s watchdog is held off while a recovery runs, so
            // this loop has to give the server another chance itself.
            let failed = attempt - 1;
            if failed > 0
                && failed.is_multiple_of(recovery.restart_every.max(1))
                && let Some(server) = &self.server
            {
                server.restart("the server still does not see the keyboard");
            }
            let mut ops = lock(&self.ops);
            if ops.generation != generation {
                return;
            }
            let tried = self.apply(
                &mut ops,
                &resume.settings,
                &resume.overrides,
                resume.profile.as_deref(),
            );
            // Our own apply moves the counter; only someone else's change must stop us.
            generation = ops.generation;
            match tried {
                Ok(_) => {
                    eprintln!("sidewinderd: resumed {}", resume.settings.effect.as_str());
                    return;
                }
                Err(Failure {
                    code: ErrorCode::Safety,
                    ..
                }) => break,
                Err(failure) => eprintln!(
                    "sidewinderd: resume attempt {attempt}/{} failed: {}",
                    recovery.attempts, failure.message
                ),
            }
        }

        // The last resort: a plain, visible colour, so a failed recovery never
        // leaves the keyboard dark.
        eprintln!("sidewinderd: giving up on resuming; applying a safe static colour");
        let fallback = safe_fallback();
        for attempt in 1..=recovery.fallback_attempts {
            {
                let mut ops = lock(&self.ops);
                if ops.generation != generation {
                    return;
                }
                let tried = self.apply(&mut ops, &fallback, &Overrides::default(), None);
                generation = ops.generation;
                match tried {
                    Ok(_) => return,
                    Err(failure) => eprintln!(
                        "sidewinderd: fallback attempt {attempt}/{} failed: {}",
                        recovery.fallback_attempts, failure.message
                    ),
                }
            }
            if !self.nap(recovery.fallback_retry) {
                return;
            }
        }
        eprintln!("sidewinderd: the fallback failed too; the keyboard's state is unknown");
    }

    /// Periodic housekeeping, called every few seconds: recover a stream that
    /// died, and now and then check that the OpenRGB server still sees the
    /// keyboard while a picture is being streamed (two misses in a row restart
    /// it). Returns quickly unless it has to recover.
    pub fn tick(&self) {
        if lock(&self.shared).stream_failed {
            self.recover_with("streaming failed", true);
            return;
        }
        if self.server.is_none() || self.recovering.load(Ordering::Acquire) {
            return;
        }
        let check_now = {
            let mut ticks = lock(&self.ticks);
            ticks.count += 1;
            ticks
                .count
                .is_multiple_of(self.options.recovery.check_every_ticks.max(1))
        };
        if !check_now {
            return;
        }
        if lock(&self.ops).resume.is_none() {
            lock(&self.ticks).misses = 0;
            return;
        }
        let seen = lock(&self.backend).detect(self.device).is_ok();
        let misses = {
            let mut ticks = lock(&self.ticks);
            ticks.misses = if seen { 0 } else { ticks.misses + 1 };
            ticks.misses
        };
        if misses >= 2 {
            lock(&self.ticks).misses = 0;
            self.recover("the OpenRGB server cannot see the keyboard");
        }
    }
}

/// Clears a flag when dropped.
struct Clear<'a>(&'a AtomicBool);

impl Drop for Clear<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// A plain static colour at a comfortable brightness: the documented restore.
fn safe_fallback() -> Settings {
    let mut settings = Settings {
        brightness: 80,
        ..Settings::default()
    };
    settings.effect = EffectId::STATIC;
    settings
        .params
        .set("colour", Value::Colour(Rgb::new(0x00, 0xAA, 0xFF)));
    settings
}

/// Everything the streaming thread needs.
struct Stream {
    device: &'static DeviceDef,
    layout: Arc<Layout>,
    backend: Arc<Mutex<Box<dyn Backend>>>,
    shared: Arc<Mutex<Shared>>,
    settings: Settings,
    overrides: Overrides,
}

impl Stream {
    fn frame(&self, time: f32) -> Option<Frame> {
        let full = compose(&self.settings, &self.overrides, &self.layout, time);
        // A frame that would leave the board dark is skipped, never sent.
        if is_dark(&full, &self.layout, self.settings.brightness) {
            return None;
        }
        Some(full.scaled(f32::from(self.settings.brightness) / 100.0))
    }
}

/// A running software effect.
struct Runner {
    stop: Sender<()>,
    handle: JoinHandle<()>,
}

impl Runner {
    fn start(stream: Stream, interval: Duration) -> Self {
        let (stop, wake) = mpsc::channel::<()>();
        let handle = thread::spawn(move || {
            let started = Instant::now();
            loop {
                let tick = Instant::now();
                if let Some(frame) = stream.frame(started.elapsed().as_secs_f32()) {
                    let sent = lock(&stream.backend).send_frame(stream.device, &frame);
                    if let Err(e) = sent {
                        eprintln!("sidewinderd: streaming stopped: {e}");
                        let mut shared = lock(&stream.shared);
                        shared.streaming = None;
                        shared.stream_failed = true;
                        shared.connected = !matches!(e, BackendError::NotFound(_));
                        break;
                    }
                }
                match wake.recv_timeout(interval.saturating_sub(tick.elapsed())) {
                    Err(RecvTimeoutError::Timeout) => {}
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                }
            }
        });
        Self { stop, handle }
    }

    fn stop(self) {
        // A send error only means the thread already ended.
        let _ = self.stop.send(());
        let _ = self.handle.join();
    }
}

fn parse(
    settings: &SettingsWire,
    overrides: &OverridesWire,
) -> Result<(Settings, Overrides), Failure> {
    let settings = settings
        .into_settings()
        .map_err(|e| error(ErrorCode::Invalid, e.to_string()))?;
    let overrides = overrides
        .into_overrides()
        .map_err(|e| error(ErrorCode::Invalid, e.to_string()))?;
    Ok((settings, overrides))
}

fn parse_profile(wire: &ProfileWire) -> Result<Profile, StoreError> {
    let settings = wire
        .settings
        .into_settings()
        .map_err(|e| StoreError::Invalid(e.to_string()))?;
    let overrides = wire
        .overrides
        .into_overrides()
        .map_err(|e| StoreError::Invalid(e.to_string()))?;
    Ok(Profile {
        id: wire.id.clone(),
        name: wire.name.clone(),
        settings,
        overrides,
    })
}

/// Apply a change to a copy of the profiles, store it, and only then keep it.
fn change_profiles(
    library: &mut Library,
    change: impl FnOnce(&mut Collection) -> Result<(), StoreError>,
) -> Response {
    let mut next = library.profiles.clone();
    let outcome = change(&mut next).and_then(|()| library.persistence.save(&next));
    match outcome {
        Ok(()) => {
            library.profiles = next;
            Response::Done
        }
        Err(e) => {
            let code = if matches!(e, StoreError::Io(_) | StoreError::Corrupt { .. })
                || matches!(library.persistence, Persistence::Locked(_))
            {
                ErrorCode::Storage
            } else {
                ErrorCode::Invalid
            };
            error(code, e.to_string()).into()
        }
    }
}

/// A request that could not be carried out, kept small so it can travel in `Err`.
struct Failure {
    code: ErrorCode,
    message: String,
}

impl From<Failure> for Response {
    fn from(failure: Failure) -> Self {
        Self::Error {
            code: failure.code,
            message: failure.message,
        }
    }
}

fn error(code: ErrorCode, message: String) -> Failure {
    Failure { code, message }
}

/// Lock, treating a poisoned mutex as usable: a panicked request must not take
/// the daemon's other requests down with it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
