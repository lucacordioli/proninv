//! The process set: what runs, reconciled against the settings, and the
//! switches memory-api and screenpipe are kept in step with.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tauri::{Emitter, Manager};

use crate::services;
use crate::settings::{Credentials, Settings};
use crate::state::{app_log, http_long, http_short, AppState, MEMORY_API, SCREENPIPE, STATE_EVENT};
use crate::status::blocking;
use crate::supervisor::{self, Phase, ProcessState};
use crate::tray;

// ---- the process set -------------------------------------------------------------

pub(crate) fn runtime(state: &AppState, settings: &Settings) -> services::Runtime {
    let p = &state.paths;
    let audio = state.audio.lock().unwrap().clone();
    let ollama = if settings.ollama.path.trim().is_empty() { p.binary("ollama") } else { Some(PathBuf::from(settings.ollama.path.trim())) };
    services::Runtime {
        python: p.python(),
        screenpipe: p.binary("screenpipe"),
        ollama,
        hf_home: p.hf_home(),
        ollama_library: p.ollama_library(),
        ollama_models: p.ollama_models(),
        memory: p.memory(),
        cache_llm: p.cache_llm(),
        cache_assistant: p.cache_assistant(),
        state_capture: p.state_capture(),
        state_memory_api: p.state_memory_api(),
        screenpipe_data: p.screenpipe_data(),
        screenpipe_key: p.screenpipe_key(),
        default_input: audio.0,
        credentials: Credentials::load(&p.credentials()).lines,
    }
}

/// One second of supervision with the probes run while the lock is
/// released: (changed, states). `apply` runs under the first lock when given.
pub(crate) fn supervise(state: &AppState, desired: Option<Vec<supervisor::ProcessSpec>>, now: Instant) -> (bool, Vec<ProcessState>) {
    let (plan, probe) = {
        let mut sup = state.supervisor.lock().unwrap();
        if let Some(d) = desired {
            sup.apply(d, now);
        }
        (sup.plan(now), sup.probe())
    };
    let results = supervisor::run_probes(probe.as_ref(), &plan);
    let mut sup = state.supervisor.lock().unwrap();
    let changed = sup.tick_with(now, &results);
    let states = sup.states(now);
    drop(sup);
    state.cache.lock().unwrap().processes = states.clone();
    (changed, states)
}

/// Make what runs match the settings, and tell the page. Blocking (the
/// probes, a spawn): call it from a `spawn_blocking` or a thread, never on
/// the main thread.
pub(crate) fn reconcile(app: &tauri::AppHandle) {
    let state = app.state::<AppState>();
    let settings = state.settings.lock().unwrap().clone();
    let rt = runtime(&state, &settings);
    let desired = services::desired(&settings, &rt);
    let (_, states) = supervise(&state, Some(desired), Instant::now());
    let _ = app.emit(STATE_EVENT, &states);
    tray::refresh(app, &settings, &states);
}

pub(crate) fn process_states(state: &AppState) -> Vec<ProcessState> {
    state.supervisor.lock().unwrap().states(Instant::now())
}

/// memory-api's writing switch follows the setting without a restart:
/// posted when it comes up and when the switch flips.
pub(crate) fn sync_writing(state: &AppState) {
    let want = state.settings.lock().unwrap().memory.writing;
    if *state.writing_posted.lock().unwrap() == Some(want) {
        return;
    }
    let running = state.supervisor.lock().unwrap().phase("memory-api") == Some(Phase::Running);
    if !running {
        return;
    }
    let ok = http_short().post(format!("{MEMORY_API}/writing")).timeout(Duration::from_secs(5)).json(&json!({"writing": if want { "on" } else { "off" }})).send()
        .map(|r| r.status().is_success())
        .unwrap_or(false);
    if ok {
        *state.writing_posted.lock().unwrap() = Some(want);
        app_log(&format!("memory-api writing {}", if want { "on" } else { "off" }));
    }
}

/// Settings › Memory › Freshness as memory-api's writer mode, posted once
/// memory-api answers and again after each of its restarts (`POST /writer`),
/// so a change needs no restart and a restart keeps the choice.
pub(crate) fn sync_writer_mode(state: &AppState) {
    let want = services::writer_mode(&state.settings.lock().unwrap().memory.freshness).to_string();
    if state.writer_mode_posted.lock().unwrap().as_deref() == Some(want.as_str()) {
        return;
    }
    let running = state.supervisor.lock().unwrap().phase("memory-api") == Some(Phase::Running);
    if !running {
        return;
    }
    let ok = http_short().post(format!("{MEMORY_API}/writer")).timeout(Duration::from_secs(5)).json(&json!({"mode": want})).send()
        .map(|r| r.status().is_success())
        .unwrap_or(false);
    if ok {
        app_log(&format!("memory-api writer mode {want}"));
        *state.writer_mode_posted.lock().unwrap() = Some(want);
    }
}

/// The audio switches follow the settings without a restart: screenpipe is
/// started with every device either switch could want (`services::audio_spec`)
/// and told over HTTP which of them to record
/// (`POST /audio/device/start|stop`). Same shape as `sync_writing`: what was
/// last posted is remembered, and the ticker forgets it after a restart so
/// it is posted again.
///
/// A stopped device is marked user-disabled, which every recovery path in
/// screenpipe's device monitor respects, so nothing turns it back on.
pub(crate) fn sync_audio(state: &AppState) {
    let settings = state.settings.lock().unwrap().clone();
    let rt = runtime(state, &settings);
    if services::audio_spec(&settings, &rt).is_none() {
        // screenpipe runs with --disable-audio: there is nothing to post to.
        *state.audio_posted.lock().unwrap() = None;
        return;
    }
    let want = services::audio_wanted(&settings, &rt);
    let have = state.audio_posted.lock().unwrap().clone().unwrap_or_else(|| services::audio_enrolled(&settings, &rt));
    let (start, stop) = services::audio_posts(&have, &want);
    if start.is_empty() && stop.is_empty() {
        *state.audio_posted.lock().unwrap() = Some(want);
        return;
    }
    if state.supervisor.lock().unwrap().phase("screenpipe") != Some(Phase::Running) {
        return;
    }
    let key = state.paths.screenpipe_key();
    let post = |route: &str, device: &String| {
        http_short()
            .post(format!("{SCREENPIPE}/audio/device/{route}"))
            .timeout(Duration::from_secs(10))
            .header("Authorization", format!("Bearer {key}"))
            .json(&json!({ "device_name": device }))
            .send()
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    };
    let mut all_ok = true;
    for d in &stop {
        let ok = post("stop", d);
        app_log(&format!("screenpipe audio stop {d}: {}", if ok { "ok" } else { "failed" }));
        all_ok &= ok;
    }
    for d in &start {
        let ok = post("start", d);
        app_log(&format!("screenpipe audio start {d}: {}", if ok { "ok" } else { "failed" }));
        all_ok &= ok;
    }
    if all_ok {
        *state.audio_posted.lock().unwrap() = Some(want);
    }
}

/// The Screen switch follows the settings without a restart: screenpipe is
/// always started with vision built but paused (`services::desired`), and
/// told here whether to capture (`POST /vision/start|stop`). Same shape as
/// `sync_audio`; the ticker forgets what was posted after a restart.
pub(crate) fn sync_vision(state: &AppState) {
    let want = state.settings.lock().unwrap().capture.screen;
    if *state.vision_posted.lock().unwrap() == Some(want) {
        return;
    }
    if state.supervisor.lock().unwrap().phase("screenpipe") != Some(Phase::Running) {
        return;
    }
    let route = if want { "start" } else { "stop" };
    let ok = http_short()
        .post(format!("{SCREENPIPE}/vision/{route}"))
        .timeout(Duration::from_secs(5))
        .header("Authorization", format!("Bearer {}", state.paths.screenpipe_key()))
        .send()
        .map(|r| r.status().is_success())
        .unwrap_or(false);
    app_log(&format!("screenpipe vision {route}: {}", if ok { "ok" } else { "failed" }));
    if ok {
        *state.vision_posted.lock().unwrap() = Some(want);
    }
}

/// "Write now": memory-api folds every queued episode into the wiki at once.
#[tauri::command]
pub(crate) async fn write_now(app: tauri::AppHandle) -> Result<Value, String> {
    blocking(move || {
        let _ = app;
        http_long().post(format!("{MEMORY_API}/drain")).timeout(Duration::from_secs(1800)).json(&json!({"force": true})).send()
            .map_err(|e| format!("memory-api did not answer: {e}"))?
            .json::<Value>().map_err(|e| e.to_string())
    })
    .await
}

pub(crate) fn save_settings(state: &AppState, settings: &Settings) -> Result<(), String> {
    {
        let mut current = state.settings.lock().unwrap();
        let c = (&current.capture, &settings.capture);
        if (c.0.screen, c.0.audio_mic, c.0.audio_system) != (c.1.screen, c.1.audio_mic, c.1.audio_system) {
            // A switch just went on: its signal gets the start-up grace from now.
            state.capture_changed_ms.store(crate::state::epoch_ms(), std::sync::atomic::Ordering::Relaxed);
        }
        *current = settings.clone();
    }
    settings.save(&state.paths.settings())
}
