//! The user's standing rules, and the quiet rule the app itself enforces.

use std::time::Duration;

use serde::Serialize;
use serde_json::Value;
use tauri::{Manager, State};

use crate::skills;
use crate::state::{http_short, AppState, SCREENPIPE};

// ---- user rules ------------------------------------------------------
// The user's standing instructions, kept in a small file and sent on top
// of every press (the assistant puts them above every prompt). The quiet
// rule is the one the app itself enforces: a line such as
//   quiet during meetings
//   quiet when app: zoom.us, Microsoft Teams
// keeps the banner hidden while such an app is in front.

#[tauri::command]
pub(crate) fn rules_get(state: State<'_, AppState>) -> String {
    std::fs::read_to_string(state.paths.rules()).unwrap_or_default()
}

#[tauri::command]
pub(crate) fn rules_set(state: State<'_, AppState>, text: String) -> Result<(), String> {
    std::fs::write(state.paths.rules(), text).map_err(|e| e.to_string())
}

pub(crate) const MEETING_APPS: &[&str] = &["zoom.us", "zoom", "microsoft teams", "teams", "webex", "facetime", "google meet", "skype"];

/// The apps the rules ask to be quiet for: the built-in meeting list when a
/// rule says "quiet during meetings", plus any "quiet when app: a, b" line.
pub(crate) fn quiet_apps(rules: &str) -> Vec<String> {
    let mut out = vec![];
    for line in rules.lines() {
        let l = line.trim().to_lowercase();
        if l.starts_with("quiet during meeting") || l.starts_with("no notification") && l.contains("meeting") {
            out.extend(MEETING_APPS.iter().map(|s| s.to_string()));
        }
        if let Some(rest) = l.strip_prefix("quiet when app:") {
            out.extend(rest.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
        }
    }
    out
}

pub(crate) fn first_real_app<'a>(newest_first: impl Iterator<Item = &'a str>) -> Option<String> {
    const OVERLAYS: &[&str] = &[
        "windowmanager",
        "notification center",
        "dock",
        "siri",
        "control center",
        "spotlight",
        "loginwindow",
        "screencaptureui",
    ];
    newest_first
        .map(str::trim)
        .find(|app| !app.is_empty() && !OVERLAYS.contains(&app.to_lowercase().as_str()))
        .map(str::to_string)
}

/// The app in front right now: screenpipe's latest frame when capture is
/// running (the app's own capture, no extra permission), else System
/// Events (one Automation prompt).
/// The app the user is actually working in, from frames newest-first.
///
/// The newest frame is often a system overlay that was briefly in front --
/// WindowManager, Notification Center, Siri, the Dock. Taking it literally
/// makes the quiet rule flicker, and a banner that appears for one second
/// during a call is exactly what that rule exists to prevent (2026-09-23).
pub(crate) fn frontmost_app(key: &str) -> Option<String> {
    let client = http_short();
    if let Ok(r) = client.get(format!("{SCREENPIPE}/search?content_type=ocr&limit=8")).timeout(Duration::from_secs(2)).header("Authorization", format!("Bearer {key}")).send() {
        if let Ok(v) = r.json::<Value>() {
            if let Some(rows) = v.pointer("/data").and_then(|d| d.as_array()) {
                let names = rows
                    .iter()
                    .filter_map(|row| row.pointer("/content/app_name").and_then(|a| a.as_str()));
                if let Some(app) = first_real_app(names) {
                    return Some(app);
                }
            }
        }
    }
    skills::osascript("tell application \"System Events\" to get name of first application process whose frontmost is true").ok().filter(|s| !s.is_empty())
}

#[derive(Serialize, Clone)]
pub(crate) struct Quiet {
    pub(crate) quiet: bool,
    pub(crate) app: Option<String>,
    pub(crate) rule: Option<String>,
}

/// Quietness from the rules and the app in front (one screenpipe call, or
/// System Events); run by the refresher, never by a command.
pub(crate) fn quiet_compute(rules: &str, key: &str) -> Quiet {
    let apps = quiet_apps(rules);
    if apps.is_empty() {
        return Quiet { quiet: false, app: None, rule: None };
    }
    let front = frontmost_app(key);
    let hit = front
        .as_ref()
        .map(|f| {
            let fl = f.to_lowercase();
            apps.iter().any(|a| fl.contains(a) || a.contains(&fl))
        })
        .unwrap_or(false);
    Quiet { quiet: hit, app: front, rule: if hit { Some("quiet: a meeting app is in front".into()) } else { None } }
}

/// The banner asks every second; the answer is the refresher's (≤ 2 s old).
#[tauri::command]
pub(crate) async fn quiet_now(app: tauri::AppHandle) -> Result<Quiet, String> {
    Ok(app.state::<AppState>().cache.lock().unwrap().quiet.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The quiet rule asks what is in front. A system overlay that was
    /// briefly on top is not what the user is working in, and believing it
    /// lets a banner through during a call (2026-09-23).
    #[test]
    fn the_app_in_front_is_not_a_passing_system_overlay() {
        use crate::rules::first_real_app;
        let newest_first = ["WindowManager", "Notification Center", "Zoom", "Code"];
        assert_eq!(first_real_app(newest_first.into_iter()).as_deref(), Some("Zoom"));

        // The ordinary case is untouched: the newest frame is the answer.
        assert_eq!(first_real_app(["Zoom", "Code"].into_iter()).as_deref(), Some("Zoom"));
        // Blanks (an unattributed frame) are skipped, not returned.
        assert_eq!(first_real_app(["", "  ", "Zoom"].into_iter()).as_deref(), Some("Zoom"));
        // Nothing but overlays: say nothing and let the caller fall back.
        assert_eq!(first_real_app(["Dock", "Siri"].into_iter()), None);
        assert_eq!(first_real_app([].into_iter()), None);
    }

    /// A first run is quiet during calls. 2026-09-23: rules.md was never
    /// created, so nothing was ever quiet and a card could slide over a
    /// live video call.
    #[test]
    fn a_fresh_install_is_quiet_during_meetings() {
        use crate::rules::quiet_apps;
        let seeded = "quiet during meetings\n";
        let apps = quiet_apps(seeded);
        assert!(apps.iter().any(|a| a == "zoom.us"), "{apps:?}");
        assert!(apps.iter().any(|a| a.contains("teams")), "{apps:?}");

        // And deleting the line is how the user says they want it anyway.
        assert!(quiet_apps("").is_empty());
    }
}
