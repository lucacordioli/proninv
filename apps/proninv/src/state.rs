//! What every module shares: the constants, `AppState`, the status cache and its
//! refresher, the HTTP clients, the notice, and the two log lines.

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use tauri::{Emitter, Manager, State};

use crate::capture_truth::{judge, Inputs, Signals};
use crate::paths::Paths;
use crate::permissions::{helper_at, refresh_audio, screen_permission};
use crate::rules::{quiet_compute, Quiet};
use crate::settings::{Credentials, Settings};
use crate::status::{capture_latest, chrono_today, memory_activity, ram_gb, spend, RuntimeInfo, Spend};
use crate::supervisor::{ProcessState, Supervisor};

/// The banner's settings event: emitted with the new `Settings` when they change.
pub(crate) const SETTINGS_EVENT: &str = "proninv://settings";

pub(crate) const ASSISTANT: &str = "http://127.0.0.1:8100";

pub(crate) const MEMORY_API: &str = "http://127.0.0.1:8000";

pub(crate) const SCREENPIPE: &str = "http://127.0.0.1:3030";

pub(crate) const OLLAMA: &str = "http://127.0.0.1:11434";

pub(crate) const PRESS_TIMEOUT: Duration = Duration::from_secs(240);

pub(crate) const STATE_EVENT: &str = "proninv://state";

/// What is really recording changed: the new `capture_truth::Signals`.
pub(crate) const SIGNALS_EVENT: &str = "proninv://signals";

/// A press began or ended: `{pressing, since_ms}`. The banner and the
/// window show it at once; both also poll `press_state` for a page that
/// missed the event (2026-09-27).
pub(crate) const PRESS_EVENT: &str = "proninv://press";

pub(crate) struct AppState {
    pub(crate) paths: Paths,
    pub(crate) settings: Mutex<Settings>,
    pub(crate) supervisor: Arc<Mutex<Supervisor>>,
    /// (default input, default output) CoreAudio names, from the helper.
    /// (default input, default output, every input) from `proninv-helper audio-devices`.
    pub(crate) audio: Mutex<(Option<String>, Option<String>, Vec<String>)>,
    /// What memory-api last accepted for its writing switch.
    pub(crate) writing_posted: Mutex<Option<bool>>,
    /// What memory-api last accepted for its writer mode (Settings › Freshness).
    pub(crate) writer_mode_posted: Mutex<Option<String>>,
    /// What screenpipe was last told to record, by device name (the audio
    /// switches are posted, not restarted); `None` after a restart, when the
    /// enrolled set is whatever the spec asked for.
    pub(crate) audio_posted: Mutex<Option<Vec<String>>>,
    /// What screenpipe was last told about the Screen switch
    /// (`POST /vision/start|stop`); `None` after a restart, when vision is
    /// paused again (it is always started paused).
    pub(crate) vision_posted: Mutex<Option<bool>>,
    /// A view the window should open on next show (from the tray menu).
    pub(crate) pending_view: Mutex<Option<String>>,
    /// Set to stop a running `ollama_pull`.
    pub(crate) pull_cancel: Arc<std::sync::atomic::AtomicBool>,
    /// A line for the banner when a press could not answer (and when).
    pub(crate) notice: Mutex<Option<(String, Instant)>>,
    /// Presses in flight (a hotkey press and a Regenerate can overlap) and when
    /// the first of them began. Every press path holds a `press::PressGuard`
    /// (2026-09-27: 28 s passed with nothing on screen).
    pub(crate) pressing: std::sync::atomic::AtomicU32,
    pub(crate) pressing_since: Mutex<Option<Instant>>,
    /// Why the press hotkey is not working, when it is not. `None` means
    /// it registered (or the user cleared it on purpose).
    pub(crate) hotkey_error: Mutex<Option<String>>,
    /// What `status` and `quiet_now` answer from: filled by the ticker and
    /// the refresher threads, never by a command (a command is a mutex read).
    pub(crate) cache: Mutex<StatusCache>,
    /// When a capture switch last changed (epoch ms): a signal switched on
    /// is "starting", not "not recording", for `capture_truth::STARTUP_GRACE_MS`.
    pub(crate) capture_changed_ms: std::sync::atomic::AtomicU64,
}

pub(crate) fn epoch_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// The slow parts of the status, refreshed in the background: the
/// process states every tick, the HTTP-derived parts every `CACHE_HTTP_EVERY`.
#[derive(Clone)]
pub(crate) struct StatusCache {
    pub(crate) spend: Spend,
    pub(crate) ram_gb: u32,
    pub(crate) runtime: RuntimeInfo,
    pub(crate) support_dir: String,
    pub(crate) memory_dir: String,
    pub(crate) has_azure: bool,
    pub(crate) capture_latest: Value,
    pub(crate) activity: Value,
    pub(crate) memory_api: bool,
    pub(crate) assistant: bool,
    pub(crate) processes: Vec<ProcessState>,
    pub(crate) quiet: Quiet,
    /// The assistant's `/queue` as last seen (for the banner watchdog).
    pub(crate) queue: Option<Value>,
    /// Screen recording and microphone, as macOS has them now. In the cache
    /// because the Permissions card read them once at boot and then went
    /// stale (2026-09-22: "denied" left on the card after the grant).
    pub(crate) permissions: Permissions,
    /// screenpipe's `GET /audio/device/status`: which device is actually
    /// recording, so a pinned microphone that was unplugged is visible
    /// rather than silently replaced by the built-in one.
    pub(crate) audio_status: Value,
    /// screenpipe's `GET /capture/status` and when it was fetched.
    pub(crate) capture_status: Option<(Instant, Value)>,
    /// What is really recording (`capture_truth::judge`), refreshed with
    /// the HTTP part; the tray, the window and the banner show only this.
    pub(crate) signals: Signals,
    /// When the HTTP-derived parts were last refreshed.
    pub(crate) http_at: Option<Instant>,
}

/// "granted" | "denied" | "unknown" for each.
#[derive(Serialize, Clone, PartialEq)]
pub(crate) struct Permissions {
    pub(crate) screen: String,
    pub(crate) microphone: String,
}

pub(crate) const CACHE_HTTP_EVERY: Duration = Duration::from_secs(2);

impl StatusCache {
    pub(crate) fn new(paths: &Paths) -> Self {
        let s = |x: Option<PathBuf>| x.map(|p| p.to_string_lossy().into_owned());
        StatusCache {
            spend: Spend::default(),
            ram_gb: ram_gb(),
            runtime: RuntimeInfo {
                bundled: paths.resource("python").is_some(),
                python: s(paths.python()),
                screenpipe: s(paths.binary("screenpipe")),
                ollama: s(paths.binary("ollama")),
                helper: s(paths.binary("proninv-helper")),
                models_bundled: paths.resource("models/ollama").is_some(),
            },
            support_dir: paths.support().to_string_lossy().into_owned(),
            memory_dir: paths.memory().to_string_lossy().into_owned(),
            has_azure: Credentials::load(&paths.credentials()).has_azure(),
            capture_latest: json!({"screen": null, "mic": null, "system": null}),
            activity: Value::Null,
            memory_api: false,
            assistant: false,
            processes: vec![],
            quiet: Quiet { quiet: false, app: None, rule: None },
            queue: None,
            permissions: Permissions { screen: "unknown".into(), microphone: "unknown".into() },
            audio_status: Value::Null,
            capture_status: None,
            signals: Signals::default(),
            http_at: None,
        }
    }

    /// Is the HTTP-derived part due for a refresh?
    pub(crate) fn http_due(&self, now: Instant) -> bool {
        self.http_at.map(|t| now.duration_since(t) >= CACHE_HTTP_EVERY).unwrap_or(true)
    }
}

/// The HTTP-derived part of the cache, gathered with no lock held.
pub(crate) struct HttpSnapshot {
    pub(crate) has_azure: bool,
    pub(crate) capture_latest: Value,
    pub(crate) activity: Value,
    pub(crate) memory_api: bool,
    pub(crate) assistant: bool,
    pub(crate) quiet: Quiet,
    pub(crate) queue: Option<Value>,
    pub(crate) audio_status: Value,
    pub(crate) capture_status: Option<Value>,
}

/// Gather the slow parts (up to a few seconds of HTTP); the caller holds no lock.
pub(crate) fn gather_http(paths: &Paths, capture_on: bool) -> HttpSnapshot {
    let key = paths.screenpipe_key();
    HttpSnapshot {
        has_azure: Credentials::load(&paths.credentials()).has_azure(),
        capture_latest: if capture_on { capture_latest(&key) } else { json!({"screen": null, "mic": null, "system": null}) },
        activity: memory_activity(),
        memory_api: healthy(MEMORY_API),
        assistant: healthy(ASSISTANT),
        quiet: quiet_compute(&std::fs::read_to_string(paths.rules()).unwrap_or_default(), &key),
        queue: http_short().get(format!("{ASSISTANT}/queue")).send().ok().and_then(|r| r.json::<Value>().ok()),
        audio_status: if capture_on { audio_device_status(&key) } else { Value::Null },
        capture_status: if capture_on { capture_status(&key) } else { None },
    }
}

/// screenpipe's `GET /capture/status` (thesis route): what each device and
/// the screen have really delivered. `None` when screenpipe does not answer.
pub(crate) fn capture_status(key: &str) -> Option<Value> {
    http_short().get(format!("{SCREENPIPE}/capture/status")).timeout(Duration::from_secs(2))
        .header("Authorization", format!("Bearer {key}")).send().ok()
        .filter(|r| r.status().is_success())
        .and_then(|r| r.json::<Value>().ok())
}

/// A capture daemon's `last_ok_ms` from its heartbeat file
/// (`window_buffer/heartbeat.py`).
pub(crate) fn heartbeat_ok_ms(paths: &Paths, name: &str) -> Option<u64> {
    let text = std::fs::read_to_string(paths.state_capture().join("heartbeat").join(format!("{name}.json"))).ok()?;
    serde_json::from_str::<Value>(&text).ok()?.get("last_ok_ms")?.as_u64()
}

/// Tell the assistant to hold unasked cards back, or to let them through
/// (`POST /study/hold`, pipeline/proactive_loop.py). True when it took.
pub(crate) fn sync_hold(hold: bool) -> bool {
    match http_short().post(format!("{ASSISTANT}/study/hold")).timeout(Duration::from_secs(2)).json(&json!({"hold": hold})).send() {
        Ok(r) if r.status().is_success() => {
            app_log(&format!("study: unasked cards {}", if hold { "held (a quiet app is in front)" } else { "released" }));
            true
        }
        Ok(r) => { app_log(&format!("study: hold {hold} refused: {}", r.status())); false }
        Err(e) => { app_log(&format!("study: hold {hold} not delivered: {e}")); false }
    }
}

/// Judge the signals from what the cache holds now.
pub(crate) fn signals_now(state: &AppState) -> Signals {
    let settings = state.settings.lock().unwrap().clone();
    let screenpipe_up = state.supervisor.lock().unwrap().phase("screenpipe") == Some(crate::supervisor::Phase::Running);
    let cache = state.cache.lock().unwrap();
    let status = cache.capture_status.as_ref().map(|(at, v)| (v, at.elapsed().as_millis() as u64));
    let changed = state.capture_changed_ms.load(std::sync::atomic::Ordering::Relaxed);
    let since = cache.processes.iter().find(|p| p.id == "screenpipe").map(|p| epoch_ms().saturating_sub(p.since_seconds * 1000));
    judge(&Inputs {
        settings: &settings,
        screenpipe_up,
        status,
        memory_ok_ms: (heartbeat_ok_ms(&state.paths, "window-buffer"), heartbeat_ok_ms(&state.paths, "ingest-forwarder")),
        capture_since_ms: Some(since.map_or(changed, |s| s.max(changed))),
        now_ms: epoch_ms(),
    })
}

/// screenpipe's per-device recording state (`GET /audio/device/status`):
/// `[{name, is_running, is_user_disabled}]`, empty when audio is disabled.
pub(crate) fn audio_device_status(key: &str) -> Value {
    http_short().get(format!("{SCREENPIPE}/audio/device/status")).timeout(Duration::from_secs(2))
        .header("Authorization", format!("Bearer {key}")).send().ok()
        .and_then(|r| r.json::<Value>().ok())
        .unwrap_or(Value::Null)
}

/// The background refresher: the HTTP-derived parts of the cache every
/// `CACHE_HTTP_EVERY`, on its own thread so a slow screenpipe never
/// delays the supervisor's tick.
pub(crate) fn start_refresher(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        // The microphone check spawns the helper, so it is asked at most
        // every 30 s once granted, and on every pass while it is not (the
        // user is in System Settings then and the card must follow).
        let mut mic: Option<(Instant, String)> = None;
        // Study mode (2026-10-11): the quiet rule also holds the loop's
        // unasked cards back and lets them through when the quiet app leaves
        // the front (source "quiet", assistant/app.py `/study/hold`). The
        // scripted call itself is held by the study runner (source "call",
        // 2026-10-13): a full-screen player reports Finder as the front app,
        // and a session's rules.md lists no quiet apps at all, so in a
        // session this posts nothing but one release. What the assistant
        // was last told, so it is told only on a change -- and again after
        // a failure, when it was not up yet.
        let mut told_hold: Option<bool> = None;
        loop {
            let state = app.state::<AppState>();
            let due = state.cache.lock().unwrap().http_due(Instant::now());
            if !due {
                std::thread::sleep(Duration::from_millis(200));
                continue;
            }
            let capture_on = state.settings.lock().unwrap().capture_on();
            let snap = gather_http(&state.paths, capture_on);
            if mic.as_ref().map(|(at, v)| v != "granted" || at.elapsed() >= Duration::from_secs(30)).unwrap_or(true) {
                mic = Some((Instant::now(), helper_at(&state.paths, &["permissions", "check", "microphone"]).unwrap_or_else(|_| "unknown".into())));
                // and the device list with it, so a microphone plugged in
                // after launch reaches the picker without a switch flip
                refresh_audio(&state);
            }
            let permissions = Permissions {
                screen: screen_permission(false),
                microphone: mic.as_ref().map(|(_, v)| v.clone()).unwrap_or_else(|| "unknown".into()),
            };
            let now_local = chrono_today();
            let spent = spend(&state.paths.cache_llm().join("ledger.jsonl"), &now_local.0, &now_local.1);
            let mut c = state.cache.lock().unwrap();
            c.spend = spent;
            c.has_azure = snap.has_azure;
            c.capture_latest = snap.capture_latest;
            c.activity = snap.activity;
            c.memory_api = snap.memory_api;
            c.assistant = snap.assistant;
            c.quiet = snap.quiet.clone();
            c.queue = snap.queue;
            c.audio_status = snap.audio_status;
            c.capture_status = snap.capture_status.map(|v| (Instant::now(), v));
            c.permissions = permissions;
            c.http_at = Some(Instant::now());
            drop(c);
            let in_study = state.settings.lock().unwrap().study_condition().is_some();
            if in_study && told_hold != Some(snap.quiet.quiet) {
                told_hold = sync_hold(snap.quiet.quiet).then_some(snap.quiet.quiet);
            } else if !in_study {
                told_hold = None;
            }
            // What is really recording. A change repaints the tray and goes
            // to the log; nothing else is said to the person (2026-09-28).
            let signals = signals_now(&state);
            let before = std::mem::replace(&mut state.cache.lock().unwrap().signals, signals.clone());
            if before != signals {
                app_log(&format!("capture signals: {}", if signals.describe().is_empty() { "all off".into() } else { signals.describe() }));
                let settings = state.settings.lock().unwrap().clone();
                let procs = state.cache.lock().unwrap().processes.clone();
                crate::tray::refresh(&app, &settings, &procs);
                let _ = app.emit(crate::state::SIGNALS_EVENT, &signals);
            }
        }
    });
}

/// How long a notice stays in the banner.
pub(crate) const NOTICE_FOR: Duration = Duration::from_secs(8);

pub(crate) fn notice_text(notice: &Option<(String, Instant)>, now: Instant) -> Option<String> {
    notice.as_ref().filter(|(_, at)| now.duration_since(*at) < NOTICE_FOR).map(|(t, _)| t.clone())
}

pub(crate) fn set_notice(app: &tauri::AppHandle, text: &str) {
    banner_log(&format!("notice: {text}"));
    *app.state::<AppState>().notice.lock().unwrap() = Some((text.to_string(), Instant::now()));
}

/// The banner polls this beside the queue: a notice shows when no card is live.
#[tauri::command]
pub(crate) fn banner_notice(state: State<'_, AppState>) -> Option<String> {
    notice_text(&state.notice.lock().unwrap(), Instant::now())
}

/// Two long-lived blocking clients (a connection pool each, no per-call
/// TLS/DNS setup): `http_short` for probes and small reads (3 s), `http_long`
/// for a press (`PRESS_TIMEOUT`). A call wanting something in between sets a
/// per-request `.timeout(..)`, which overrides the client's.
pub(crate) fn http_short() -> &'static reqwest::blocking::Client {
    static CLIENT: std::sync::OnceLock<reqwest::blocking::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| reqwest::blocking::Client::builder().timeout(Duration::from_secs(3)).build().expect("a blocking http client"))
}

pub(crate) fn http_long() -> &'static reqwest::blocking::Client {
    static CLIENT: std::sync::OnceLock<reqwest::blocking::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| reqwest::blocking::Client::builder().timeout(PRESS_TIMEOUT).build().expect("a blocking http client"))
}

pub(crate) fn healthy(url: &str) -> bool {
    http_short().get(format!("{url}/health")).send().map(|r| r.status().is_success()).unwrap_or(false)
}

pub(crate) fn app_log(line: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(std::env::temp_dir().join("proninv-app.log")) {
        let _ = writeln!(f, "{line}");
    }
}

pub(crate) fn banner_log(line: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(std::env::temp_dir().join("proninv-banner.log")) {
        let _ = writeln!(f, "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_refreshes_its_http_part_every_two_seconds() {
        let paths = Paths::with(std::env::temp_dir().join(format!("proninv-cache-{}", std::process::id())), None, None, std::env::temp_dir());
        let mut c = StatusCache::new(&paths);
        let t = Instant::now();
        assert!(c.http_due(t), "never refreshed: due");
        assert!(!c.has_azure && c.processes.is_empty() && c.activity.is_null());
        assert_eq!(c.capture_latest["screen"], Value::Null);
        c.http_at = Some(t);
        assert!(!c.http_due(t + Duration::from_secs(1)));
        assert!(c.http_due(t + CACHE_HTTP_EVERY));
        // the pieces a command reads are plain clones: same shape as before
        assert_eq!(c.support_dir, paths.support().to_string_lossy());
        let _ = std::fs::remove_dir_all(paths.support());
    }

    #[test]
    fn a_notice_shows_for_a_while_then_goes() {
        let at = std::time::Instant::now();
        let n = Some(("Microphone is off".to_string(), at));
        assert_eq!(super::notice_text(&n, at + std::time::Duration::from_secs(3)).as_deref(), Some("Microphone is off"));
        assert_eq!(super::notice_text(&n, at + std::time::Duration::from_secs(9)), None);
        assert_eq!(super::notice_text(&None, at), None);
    }
}
