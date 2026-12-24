//! Permissions and devices: the screen-recording and microphone grants, the
//! helper that asks for them, and the audio device list.

use std::process::{Command, Stdio};

use serde_json::{json, Value};
use tauri::State;

use crate::paths::Paths;
use crate::settings::Settings;
use crate::state::{app_log, AppState};

// ---- permissions and devices ------------------------------------------------------------
// Screen recording is asked by the app process itself: macOS files the
// grant under the process that asks, and the prompt must carry proninv's
// name. The microphone goes through the helper (AVFoundation).

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
}

pub(crate) fn screen_permission(request: bool) -> String {
    let ok = unsafe { if request { CGRequestScreenCaptureAccess() } else { CGPreflightScreenCaptureAccess() } };
    if ok { "granted".into() } else { "denied".into() }
}

pub(crate) fn helper_at(paths: &Paths, args: &[&str]) -> Result<String, String> {
    let bin = paths.binary("proninv-helper").ok_or("proninv-helper is not in the bundle")?;
    let out = Command::new(bin).args(args).stdin(Stdio::null()).output().map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub(crate) fn helper(state: &AppState, args: &[&str]) -> Result<String, String> {
    helper_at(&state.paths, args)
}

/// "granted" | "denied" | "unknown" for microphone | screen.
#[tauri::command]
pub(crate) fn permission_check(state: State<'_, AppState>, what: String) -> String {
    if what == "screen" {
        return screen_permission(false);
    }
    helper(&state, &["permissions", "check", &what]).unwrap_or_else(|_| "unknown".into())
}

#[tauri::command]
pub(crate) async fn permission_request(state: State<'_, AppState>, what: String) -> Result<String, String> {
    if what == "screen" {
        return Ok(screen_permission(true));
    }
    let bin = state.paths.binary("proninv-helper").ok_or("proninv-helper is not in the bundle")?;
    tauri::async_runtime::spawn_blocking(move || {
        let out = Command::new(bin).args(["permissions", "request", &what]).stdin(Stdio::null()).output().map_err(|e| e.to_string())?;
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Which switches need the microphone grant. System audio does too:
/// screenpipe asks for it whenever audio is enabled at all
/// (`need_audio = !disable_audio`,
/// capture/screenpipe/crates/screenpipe-engine/src/bin/screenpipe-engine.rs:786).
pub(crate) fn needs_microphone(settings: &Settings) -> bool {
    settings.capture.audio_mic || settings.capture.audio_system
}

/// Ask for the microphone once, at launch, before any child can.
///
/// macOS files a grant under the process that asks, and three binaries here
/// could ask: the app, the helper and screenpipe. screenpipe asks on *every*
/// start and then blocks up to two minutes polling for the answer
/// (screenpipe-engine.rs:780-869), which is a two-minute capture outage on
/// the first launch after a rebuild. So the helper — a child of the app,
/// signed with the same identity, so the grant is filed under
/// it.polimi.thesis.proninv — asks first, before the supervisor starts
/// anything, and screenpipe's own ask is a no-op ever after (2026-09-22).
pub(crate) fn ask_microphone_at_launch(paths: &Paths, settings: &Settings) {
    if !needs_microphone(settings) {
        return;
    }
    let have = helper_at(paths, &["permissions", "check", "microphone"]).unwrap_or_else(|_| "unknown".into());
    if have == "granted" {
        return;
    }
    app_log(&format!("microphone not granted to this build ({have}); asking before the services start"));
    let answer = helper_at(paths, &["permissions", "request", "microphone"]).unwrap_or_else(|e| format!("helper failed: {e}"));
    app_log(&format!("microphone: {answer}"));
}

#[tauri::command]
pub(crate) fn open_privacy_settings(pane: String) -> Result<(), String> {
    let anchor = match pane.as_str() {
        "screen" => "Privacy_ScreenCapture",
        "microphone" => "Privacy_Microphone",
        "automation" => "Privacy_Automation",
        _ => "Privacy",
    };
    Command::new("/usr/bin/open").arg(format!("x-apple.systempreferences:com.apple.preference.security?{anchor}")).status().map(|_| ()).map_err(|e| e.to_string())
}

pub(crate) fn refresh_audio(state: &AppState) {
    if let Ok(text) = helper(state, &["audio-devices"]) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            let name = |k: &str| v[k].as_str().filter(|s| !s.is_empty()).map(|s| s.to_string());
            let inputs = v["input"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
            *state.audio.lock().unwrap() = (name("default_input"), name("default_output"), inputs);
        }
    }
}

#[tauri::command]
pub(crate) fn audio_devices(state: State<'_, AppState>) -> Value {
    refresh_audio(&state);
    helper(&state, &["audio-devices"]).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(json!({"input": [], "output": []}))
}
