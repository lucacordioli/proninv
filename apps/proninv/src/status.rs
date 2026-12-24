//! Status and switches: the snapshot the page paints, spend, and every
//! settings, credentials, model and process command.

use std::process::Command;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use tauri::{Emitter, Manager, State};

use crate::hotkeys::register_hotkeys;
use crate::permissions::refresh_audio;
use crate::process::{process_states, reconcile, save_settings, sync_audio, sync_vision, sync_writer_mode, sync_writing};
use crate::services;
use crate::settings::{Credentials, Settings};
use crate::state::{http_short, AppState, Permissions, MEMORY_API, OLLAMA, SCREENPIPE, SETTINGS_EVENT};
use crate::supervisor::ProcessState;

/// What the model calls cost, read from the ledger both services append
/// to (`cache/llm/ledger.jsonl`). Today and this month, in dollars, from
/// the provider's own figures -- estimated only for the rows written
/// before the app recorded a cost (2026-09-23).
#[derive(Serialize, Clone, Default, PartialEq)]
pub(crate) struct Spend {
    pub(crate) today: f64,
    pub(crate) month: f64,
    pub(crate) calls_today: u32,
    /// Prompt tokens the provider served from its cache, today, as a percentage.
    pub(crate) cached_pct_today: u32,
}

pub(crate) fn spend(path: &std::path::Path, today: &str, month: &str) -> Spend {
    // $ per million tokens for the models this app can be pointed at; only
    // used for rows older than the `usd` field.
    fn rate(model: &str) -> (f64, f64, f64) {
        let name = model.rsplit('/').next().unwrap_or(model).to_lowercase();
        for (prefix, input, output, cached) in [
            ("gpt-5-nano", 0.05, 0.40, 0.005), ("gpt-5-mini", 0.25, 2.00, 0.025), ("gpt-5", 1.25, 10.0, 0.125),
            ("gpt-4.1-nano", 0.10, 0.40, 0.025), ("gpt-4.1-mini", 0.40, 1.60, 0.10), ("gpt-4.1", 2.00, 8.00, 0.50),
        ] {
            if name.starts_with(prefix) {
                return (input, output, cached);
            }
        }
        (0.0, 0.0, 0.0)
    }
    let Ok(text) = std::fs::read_to_string(path) else { return Spend::default() };
    let mut out = Spend::default();
    let (mut prompt, mut cached) = (0u64, 0u64);
    for line in text.lines().rev() {
        let Ok(row) = serde_json::from_str::<Value>(line) else { continue };
        // Compared on the second, and only on the seconds: the two
        // services stamp the same instant differently ("...Z" and
        // "...+00:00"), and those suffixes do not sort together.
        let at = row["at"].as_str().unwrap_or("");
        let at = at.get(..19).unwrap_or(at);
        if at < month {
            break; // the file is append-only, so the first row before this month ends it
        }
        let usd = match row["usd"].as_f64() {
            Some(u) if u > 0.0 => u,
            _ => {
                let (ri, ro, rc) = rate(row["model"].as_str().unwrap_or(""));
                let c = row["cached_tokens"].as_u64().unwrap_or(0);
                let fresh = row["prompt_tokens"].as_u64().unwrap_or(0).saturating_sub(c);
                let outs = row["completion_tokens"].as_u64().unwrap_or(0);
                (fresh as f64 * ri + c as f64 * rc + outs as f64 * ro) / 1e6
            }
        };
        out.month += usd;
        if at >= today {
            out.today += usd;
            out.calls_today += 1;
            prompt += row["prompt_tokens"].as_u64().unwrap_or(0);
            cached += row["cached_tokens"].as_u64().unwrap_or(0);
        }
    }
    if prompt > 0 {
        out.cached_pct_today = ((cached as f64 / prompt as f64) * 100.0).round() as u32;
    }
    out
}

/// Where the local day and the local month begin, as UTC instants the
/// ledger's own stamps can be compared against:
/// ("2026-09-22T21:00:00", "2026-08-31T21:00:00") at UTC+3.
pub(crate) fn chrono_today() -> (String, String) {
    // The start of the local day and of the local month, each expressed
    // as a UTC instant, because that is what the ledger's stamps are.
    //
    // 2026-09-23: these were bare local date prefixes matched against
    // UTC stamps, so from local midnight until the UTC day caught up --
    // three hours in Istanbul -- nothing matched and "Spent today" read
    // $0.00 however much had been pressed. The app has no date library,
    // so /bin/date does the conversion.
    fn date(args: &[&str]) -> Option<String> {
        let out = std::process::Command::new("/bin/date").args(args).output().ok()?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (!s.is_empty()).then_some(s)
    }
    let zone = date(&["+%z"]).unwrap_or_else(|| "+0000".into());
    let day = date(&["+%Y-%m-%d"]).filter(|s| s.len() == 10).unwrap_or_else(|| "0000-00-00".into());
    let start_of = |local_day: &str| -> String {
        let when = format!("{local_day} 00:00:00 {zone}");
        date(&["-u", "-j", "-f", "%Y-%m-%d %H:%M:%S %z", &when, "+%Y-%m-%dT%H:%M:%S"])
            // Without /bin/date the prefix is still a sane window, just
            // the UTC day rather than the local one.
            .unwrap_or_else(|| format!("{local_day}T00:00:00"))
    };
    (start_of(&day), start_of(&format!("{}-01", &day[..7])))
}

// ---- status and switches -----------------------------------------------------------

#[derive(Serialize, Clone)]
pub(crate) struct RuntimeInfo {
    pub(crate) bundled: bool,
    pub(crate) python: Option<String>,
    pub(crate) screenpipe: Option<String>,
    pub(crate) ollama: Option<String>,
    pub(crate) helper: Option<String>,
    pub(crate) models_bundled: bool,
}

/// Physical memory in GB (`hw.memsize`), for the model advice.
pub(crate) fn ram_gb() -> u32 {
    Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
        .map(|b| (b / 1_073_741_824) as u32)
        .unwrap_or(0)
}

/// The newest capture time screenpipe holds, per kind: screen (OCR), mic
/// (audio from an input device), system (audio from an output device).
/// screenpipe returns newest first; a few audio rows cover both devices.
pub(crate) fn capture_latest(key: &str) -> Value {
    let mut out = json!({"screen": null, "mic": null, "system": null});
    let client = http_short();
    let bearer = format!("Bearer {key}");
    if let Ok(v) = client.get(format!("{SCREENPIPE}/search?content_type=ocr&limit=1")).timeout(Duration::from_secs(2)).header("Authorization", &bearer).send().and_then(|r| r.json::<Value>()) {
        if let Some(ts) = v.pointer("/data/0/content/timestamp").and_then(|t| t.as_str()) {
            out["screen"] = json!(ts);
        }
    }
    if let Ok(v) = client.get(format!("{SCREENPIPE}/search?content_type=audio&limit=40")).timeout(Duration::from_secs(2)).header("Authorization", &bearer).send().and_then(|r| r.json::<Value>()) {
        for item in v["data"].as_array().cloned().unwrap_or_default() {
            let c = &item["content"];
            let (Some(ts), Some(dt)) = (c["timestamp"].as_str(), c["device_type"].as_str()) else { continue };
            let key = if dt.eq_ignore_ascii_case("input") { "mic" } else { "system" };
            let better = out[key].as_str().map(|cur| ts > cur).unwrap_or(true);
            if better {
                out[key] = json!(ts);
            }
        }
    }
    out
}

/// memory-api's per-kind capture / receipt / write times (`GET /activity`).
pub(crate) fn memory_activity() -> Value {
    http_short().get(format!("{MEMORY_API}/activity")).timeout(Duration::from_secs(2)).send().ok().and_then(|r| r.json::<Value>().ok()).unwrap_or(Value::Null)
}

#[derive(Serialize)]
pub(crate) struct Status {
    pub(crate) ram_gb: u32,
    /// screenpipe's newest capture per kind (screen, mic, system), ISO times.
    pub(crate) capture_latest: Value,
    /// memory-api's `/activity`: per kind and over all, captured / received / written / pending.
    pub(crate) activity: Value,
    pub(crate) processes: Vec<ProcessState>,
    pub(crate) settings: Settings,
    pub(crate) has_azure: bool,
    pub(crate) runtime: RuntimeInfo,
    pub(crate) support_dir: String,
    pub(crate) memory_dir: String,
    pub(crate) audio: (Option<String>, Option<String>),
    /// Every input device the helper can see, for the Microphone picker.
    /// A new field: the `audio` tuple above is indexed by a test mock.
    pub(crate) audio_inputs: Vec<String>,
    /// screenpipe's `GET /audio/device/status` (see `StatusCache`).
    pub(crate) audio_status: Value,
    /// Is an audio flip an HTTP post (instant) or a screenpipe restart?
    /// `services::STOP_RELEASES_THE_MICROPHONE`; the Microphone hint says so.
    pub(crate) audio_hot_toggle: bool,
    /// What the model calls have cost, from `cache/llm/ledger.jsonl`.
    pub(crate) spend: Spend,
    /// Screen recording and microphone, from the cache: the Permissions card
    /// used to read them once at boot and then go stale.
    pub(crate) permissions: Permissions,
    pub(crate) memory_api: bool,
    pub(crate) assistant: bool,
    /// Why the press hotkey is not working, when it is not -- another app
    /// may own the combination, and a dead hotkey must say so.
    pub(crate) hotkey_error: Option<String>,
    /// What is really recording (`capture_truth`): the pills show this,
    /// never the switches.
    pub(crate) signals: crate::capture_truth::Signals,
}

/// The status from the cache and the live settings: a mutex read, no I/O
/// (the page asks every couple of seconds; the main thread never waits on
/// a service for it).
pub(crate) fn status_now(state: &AppState) -> Status {
    let settings = state.settings.lock().unwrap().clone();
    let c = state.cache.lock().unwrap().clone();
    let audio = state.audio.lock().unwrap().clone();
    Status {
        ram_gb: c.ram_gb,
        capture_latest: c.capture_latest,
        activity: c.activity,
        processes: c.processes,
        has_azure: c.has_azure,
        runtime: c.runtime,
        support_dir: c.support_dir,
        memory_dir: c.memory_dir,
        audio: (audio.0, audio.1),
        audio_inputs: audio.2,
        spend: c.spend.clone(),
        audio_status: c.audio_status,
        audio_hot_toggle: services::STOP_RELEASES_THE_MICROPHONE,
        permissions: c.permissions,
        memory_api: c.memory_api,
        assistant: c.assistant,
        hotkey_error: state.hotkey_error.lock().unwrap().clone(),
        signals: c.signals,
        settings,
    }
}

#[tauri::command]
pub(crate) async fn status(app: tauri::AppHandle) -> Result<Status, String> {
    Ok(status_now(&app.state::<AppState>()))
}

/// The `reconcile`-calling commands run off the main thread: the probes and
/// a spawn take seconds, and the window must stay responsive meanwhile.
pub(crate) async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) async fn set_capture(app: tauri::AppHandle, part: String, on: bool) -> Result<Vec<ProcessState>, String> {
    blocking(move || {
        let state = app.state::<AppState>();
        let mut settings = state.settings.lock().unwrap().clone();
        match part.as_str() {
            "screen" => settings.capture.screen = on,
            "audio_mic" => settings.capture.audio_mic = on,
            "audio_system" => settings.capture.audio_system = on,
            other => return Err(format!("unknown capture part {other}")),
        }
        if on && (part == "audio_mic" || part == "audio_system") {
            refresh_audio(&state);
        }
        save_settings(&state, &settings)?;
        let _ = app.emit(SETTINGS_EVENT, &settings);
        reconcile(&app);
        // The flip itself, before the next tick: a post when screenpipe is
        // already running the other device, nothing when the spec changed
        // (reconcile has restarted it with the new argv).
        sync_audio(&state);
        sync_vision(&state);
        Ok(process_states(&state))
    })
    .await
}

#[tauri::command]
pub(crate) async fn set_writing(app: tauri::AppHandle, on: bool) -> Result<Vec<ProcessState>, String> {
    blocking(move || {
        let state = app.state::<AppState>();
        let mut settings = state.settings.lock().unwrap().clone();
        settings.memory.writing = on;
        save_settings(&state, &settings)?;
        let _ = app.emit(SETTINGS_EVENT, &settings);
        sync_writing(&state);
        sync_writer_mode(&state);
        reconcile(&app);
        Ok(process_states(&state))
    })
    .await
}

#[tauri::command]
pub(crate) async fn set_models(app: tauri::AppHandle, writer: String, press: String, fallback: String) -> Result<Vec<ProcessState>, String> {
    if writer.trim().is_empty() || press.trim().is_empty() {
        return Err("a writer and a press model are needed".into());
    }
    blocking(move || {
        let state = app.state::<AppState>();
        let mut settings = state.settings.lock().unwrap().clone();
        settings.writer.model = writer.trim().to_string();
        settings.press.model = press.trim().to_string();
        settings.press.fallback = fallback.trim().to_string();
        save_settings(&state, &settings)?;
        let _ = app.emit(SETTINGS_EVENT, &settings);
        reconcile(&app);
        Ok(process_states(&state))
    })
    .await
}

#[tauri::command]
pub(crate) fn settings_get(state: State<'_, AppState>) -> Settings {
    state.settings.lock().unwrap().clone()
}

/// Saves, tells the banner (`proninv://settings`, so it follows the theme
/// without polling), re-registers the hotkeys, reconciles off the main thread.
#[tauri::command]
pub(crate) async fn settings_set(app: tauri::AppHandle, settings: Settings) -> Result<(), String> {
    blocking(move || {
        let state = app.state::<AppState>();
        let mut settings = settings;
        if settings.study.wizard && settings.study.wizard_token.trim().is_empty() {
            // The wizard's token, minted once the switch goes on and kept with
            // the settings: the control page's URL carries it.
            settings.study.wizard_token = random_token();
        }
        save_settings(&state, &settings)?;
        let _ = app.emit(SETTINGS_EVENT, &settings);
        register_hotkeys(&app, &settings);
        sync_writer_mode(&state);
        reconcile(&app);
        sync_audio(&state);
        Ok(())
    })
    .await
}

/// Sixteen hex characters from /dev/urandom (the clock, failing that).
pub(crate) fn random_token() -> String {
    let mut bytes = [0u8; 8];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let _ = f.read_exact(&mut bytes);
    } else {
        bytes = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)).to_le_bytes();
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// This Mac's address on the local network, for the wizard's page: the
/// address a UDP socket would leave from (nothing is sent), else loopback.
pub(crate) fn lan_address() -> String {
    std::net::UdpSocket::bind("0.0.0.0:0")
        .and_then(|s| s.connect("192.0.2.1:9").map(|_| s))
        .and_then(|s| s.local_addr())
        .map(|a| a.ip().to_string())
        .ok()
        .filter(|ip| ip != "0.0.0.0")
        .unwrap_or_else(|| "127.0.0.1".into())
}

/// The study control page's address (Settings › Study mode), with the token;
/// empty when the wizard is off.
#[tauri::command]
pub(crate) fn study_wizard_url(state: State<'_, AppState>) -> String {
    let settings = state.settings.lock().unwrap().clone();
    if !settings.wizard_on() || settings.study.wizard_token.trim().is_empty() {
        return String::new();
    }
    format!("http://{}:{}/wizard?token={}", lan_address(), crate::services::PORT_ASSISTANT, settings.study.wizard_token.trim())
}

#[derive(Serialize)]
pub(crate) struct CredentialsView {
    pub(crate) has_azure: bool,
    pub(crate) key_masked: String,
    pub(crate) base: String,
    pub(crate) version: String,
}

#[tauri::command]
pub(crate) fn credentials_get(state: State<'_, AppState>) -> CredentialsView {
    let c = Credentials::load(&state.paths.credentials());
    CredentialsView {
        has_azure: c.has_azure(),
        key_masked: c.get("AZURE_API_KEY").map(Credentials::masked).unwrap_or_default(),
        base: c.get("AZURE_API_BASE").unwrap_or_default().to_string(),
        version: c.get("AZURE_API_VERSION").unwrap_or_default().to_string(),
    }
}

/// An empty key keeps the stored one (the field shows it masked).
#[tauri::command]
pub(crate) async fn credentials_set(app: tauri::AppHandle, key: String, base: String, version: String) -> Result<CredentialsView, String> {
    blocking(move || {
        let state = app.state::<AppState>();
        let path = state.paths.credentials();
        let mut c = Credentials::load(&path);
        if !key.trim().is_empty() {
            c.set("AZURE_API_KEY", &key);
        }
        c.set("AZURE_API_BASE", &base);
        c.set("AZURE_API_VERSION", &version);
        c.save(&path)?;
        state.cache.lock().unwrap().has_azure = c.has_azure();
        reconcile(&app);
        Ok(credentials_get(app.state()))
    })
    .await
}

#[tauri::command]
pub(crate) async fn credentials_clear(app: tauri::AppHandle) -> Result<(), String> {
    blocking(move || {
        let state = app.state::<AppState>();
        let path = state.paths.credentials();
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| e.to_string())?;
        }
        state.cache.lock().unwrap().has_azure = false;
        reconcile(&app);
        Ok(())
    })
    .await
}

/// The Ollama tags present (bundled ones after the first-launch seeding, plus pulls).
#[tauri::command]
pub(crate) async fn ollama_models() -> Result<Vec<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let v: Value = http_short().get(format!("{OLLAMA}/api/tags")).timeout(Duration::from_secs(5)).send().map_err(|e| format!("Ollama is not answering: {e}"))?.json().map_err(|e| e.to_string())?;
        Ok(v["models"].as_array().map(|a| a.iter().filter_map(|m| m["name"].as_str().map(|s| s.to_string())).collect()).unwrap_or_default())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize, Clone)]
pub(crate) struct PullProgress {
    pub(crate) name: String,
    pub(crate) status: String,
    pub(crate) completed: u64,
    pub(crate) total: u64,
    pub(crate) done: bool,
    pub(crate) error: Option<String>,
}

/// Pull a model into the app's Ollama store, streaming Ollama's progress
/// lines as `proninv://pull` events; `ollama_cancel_pull` stops it.
#[tauri::command]
pub(crate) async fn ollama_pull(app: tauri::AppHandle, state: State<'_, AppState>, name: String) -> Result<(), String> {
    let cancel = state.pull_cancel.clone();
    cancel.store(false, std::sync::atomic::Ordering::SeqCst);
    tauri::async_runtime::spawn_blocking(move || {
        use std::io::BufRead;
        let emit = |p: PullProgress| { let _ = app.emit("proninv://pull", &p); };
        let mut last = PullProgress { name: name.clone(), status: "starting".into(), completed: 0, total: 0, done: false, error: None };
        emit(last.clone());
        let client = reqwest::blocking::Client::builder().timeout(None).build().map_err(|e| e.to_string())?;
        let resp = client.post(format!("{OLLAMA}/api/pull")).json(&json!({"model": name, "stream": true})).send().map_err(|e| format!("Ollama is not answering: {e}"))?;
        if !resp.status().is_success() {
            let err = format!("Ollama refused the pull: {}", resp.status());
            last.error = Some(err.clone()); last.done = true; emit(last);
            return Err(err);
        }
        for line in std::io::BufReader::new(resp).lines() {
            if cancel.load(std::sync::atomic::Ordering::SeqCst) {
                last.status = "cancelled".into(); last.done = true; emit(last);
                return Err("cancelled".into());
            }
            let Ok(line) = line else { break };
            let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
            if let Some(e) = v["error"].as_str() {
                last.error = Some(e.to_string()); last.done = true; emit(last);
                return Err(e.to_string());
            }
            last.status = v["status"].as_str().unwrap_or("").to_string();
            last.completed = v["completed"].as_u64().unwrap_or(last.completed);
            last.total = v["total"].as_u64().unwrap_or(last.total);
            emit(last.clone());
        }
        last.done = true; last.status = "done".into(); emit(last);
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) fn ollama_cancel_pull(state: State<'_, AppState>) {
    state.pull_cancel.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[tauri::command]
pub(crate) async fn model_choices(state: State<'_, AppState>) -> Result<Vec<services::ModelChoice>, String> {
    let has_azure = Credentials::load(&state.paths.credentials()).has_azure();
    let pulled = ollama_models().await.unwrap_or_default();
    Ok(services::press_choices(has_azure, &pulled))
}

#[tauri::command]
pub(crate) async fn process_restart(app: tauri::AppHandle, id: String) -> Result<Vec<ProcessState>, String> {
    blocking(move || {
        let state = app.state::<AppState>();
        state.supervisor.lock().unwrap().restart(&id, Instant::now());
        reconcile(&app);
        Ok(process_states(&state))
    })
    .await
}

#[tauri::command]
pub(crate) fn process_logs(state: State<'_, AppState>, id: String, lines: Option<usize>) -> Vec<String> {
    state.supervisor.lock().unwrap().log_tail(&id, lines.unwrap_or(200))
}

#[tauri::command]
pub(crate) fn open_logs_folder(state: State<'_, AppState>) -> Result<(), String> {
    Command::new("/usr/bin/open").arg(state.paths.logs()).status().map(|_| ()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spend_reads_the_ledger_and_prices_the_rows_that_predate_the_cost_field() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("proninv-spend-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("ledger.jsonl");
        let mut f = std::fs::File::create(&path).unwrap();
        // last month: stops the scan
        writeln!(f, r#"{{"at":"2026-08-31T10:00:00Z","model":"azure/gpt-5-nano","prompt_tokens":1000,"cached_tokens":0,"completion_tokens":10,"usd":9.0}}"#).unwrap();
        // this month, another day, with the provider's own figure
        writeln!(f, r#"{{"at":"2026-09-01T10:00:00Z","model":"azure/gpt-5-nano","prompt_tokens":1000,"cached_tokens":0,"completion_tokens":10,"usd":0.25}}"#).unwrap();
        // today, no usd: priced from the table, cached tokens at a tenth
        writeln!(f, r#"{{"at":"2026-09-23T10:00:00Z","model":"azure/gpt-5-nano","prompt_tokens":2000,"cached_tokens":1000,"completion_tokens":100}}"#).unwrap();
        // today, a disk-cache hit: a call, no cost
        writeln!(f, r#"{{"at":"2026-09-23T10:01:00Z","model":"azure/gpt-5-nano","prompt_tokens":0,"cached_tokens":0,"completion_tokens":0,"usd":0.0,"cache":"disk"}}"#).unwrap();
        drop(f);

        let s = spend(&path, "2026-09-23", "2026-09");
        let today = 1000.0 * 0.05 / 1e6 + 1000.0 * 0.005 / 1e6 + 100.0 * 0.40 / 1e6;
        assert!((s.today - today).abs() < 1e-9, "{:?}", s.today);
        assert!((s.month - (today + 0.25)).abs() < 1e-9, "{:?}", s.month);
        assert_eq!(s.calls_today, 2);
        assert_eq!(s.cached_pct_today, 50);
        assert_eq!(spend(&dir.join("nothing.jsonl"), "2026-09-23", "2026-09").today, 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The ledger stamps UTC; the user's "today" is local. Between local
    /// midnight and the UTC day catching up -- three hours in Istanbul --
    /// a bare date prefix matched nothing and the line read $0.00 however
    /// much had been pressed (2026-09-23). The window is a UTC instant.
    #[test]
    fn spend_counts_the_local_day_not_the_utc_one() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("proninv-spend-tz-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("ledger.jsonl");
        let mut f = std::fs::File::create(&path).unwrap();
        // 23:30 local on the 22nd (+03) -- yesterday, must not count
        writeln!(f, r#"{{"at":"2026-09-22T20:30:00Z","model":"azure/gpt-5-nano","usd":0.5}}"#).unwrap();
        // 00:30 local on the 23rd -- today, though still the 22nd in UTC
        writeln!(f, r#"{{"at":"2026-09-22T21:30:00Z","model":"azure/gpt-5-nano","usd":0.25}}"#).unwrap();
        // and the memory writer's own stamp shape, same instant style
        writeln!(f, r#"{{"at":"2026-09-22T22:00:00+00:00","model":"azure/gpt-5-nano","usd":0.25}}"#).unwrap();
        drop(f);

        // local midnight on the 23rd at UTC+3, as chrono_today() reports it
        let s = spend(&path, "2026-09-22T21:00:00", "2026-08-31T21:00:00");

        assert!((s.today - 0.5).abs() < 1e-9, "today: {:?}", s.today);
        assert_eq!(s.calls_today, 2, "the 23:30 row belongs to yesterday");
        assert!((s.month - 1.0).abs() < 1e-9, "month: {:?}", s.month);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
