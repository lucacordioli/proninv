//! The hotkey: a press from it, and what the press says when it comes back
//! empty.

use std::time::Duration;

use serde_json::{json, Value};
use tauri::{Emitter, Manager, State};

use crate::process::save_settings;
use crate::settings::Settings;
use crate::state::{banner_log, http_long, http_short, set_notice, AppState, ASSISTANT, MEMORY_API, SETTINGS_EVENT};
use crate::status::blocking;

/// Set the combination that presses from anywhere.
///
/// Registers BEFORE it keeps the change, and puts the old one back if the
/// new one will not take -- a hotkey that silently does nothing is the
/// worst outcome, and macOS will happily let you choose one another app
/// already owns (2026-09-23). An empty string turns it off.
#[tauri::command]
pub(crate) async fn hotkey_set(app: tauri::AppHandle, accelerator: String) -> Result<(), String> {
    blocking(move || {
        let state = app.state::<AppState>();
        let mut wanted = state.settings.lock().unwrap().clone();
        let previous = wanted.hotkeys.press.clone();
        wanted.hotkeys.press = accelerator.trim().to_string();
        if wanted.hotkeys.press == previous {
            return Ok(());
        }
        save_settings(&state, &wanted)?;
        register_hotkeys(&app, &wanted);

        if let Some(why) = state.hotkey_error.lock().unwrap().clone() {
            let mut back = wanted.clone();
            back.hotkeys.press = previous;
            let _ = save_settings(&state, &back);
            register_hotkeys(&app, &back);
            return Err(why);
        }
        let _ = app.emit(SETTINGS_EVENT, &wanted);
        Ok(())
    })
    .await
}

/// What Settings shows beside the field: the combination in force and why
/// it is not working, when it is not.
#[tauri::command]
pub(crate) fn hotkey_state(state: State<'_, AppState>) -> Value {
    json!({
        "press": state.settings.lock().unwrap().hotkeys.press,
        "error": *state.hotkey_error.lock().unwrap(),
        "default": crate::settings::DEFAULT_PRESS_HOTKEY,
    })
}

/// memory-api's writer pause: while a press runs (whisper on the last
/// seconds, then the model), no episode is folded into the wiki; the turns
/// keep coming and the queued episodes are written when the press is done.
pub(crate) fn memory_pause(paused: bool) {
    if let Err(e) = http_short().post(format!("{MEMORY_API}/pause")).json(&json!({"paused": paused})).send() {
        banner_log(&format!("memory pause {paused}: {e}"));
    }
}

/// The pipeline's own words for why a press came back empty, said plainly.
///
/// 2026-09-23: the trace text went straight into the banner, so a card
/// floating over the user's work could read "nothing composable from the
/// kept candidates". That is the language of the pipeline, not of someone
/// who just pressed a button. The raw reason stays in the log, where it is
/// worth having.
pub(crate) fn plain_reason(raw: &str) -> &'static str {
    let r = raw.to_lowercase();
    if r.contains("nothing captured") {
        "Nothing was captured in that time"
    } else if r.contains("could not read the memory") || r.contains("summary could not be written") {
        "The summary could not be made; try again"
    } else if r.contains("nothing worth summarising") {
        "Nothing worth summarising in that time"
    } else if r.contains("did not finish") {
        "Transcription did not finish; try again"
    } else if r.contains("could not be read") {
        // 2026-09-29: screenpipe did not answer the reads; this used to be
        // called "nothing said".
        "Your words could not be read yet; press again"
    } else if r.contains("no audio") {
        "Capture recorded no audio for that moment"
    } else if r.contains("nothing said") || r.contains("no transcript") || r.contains("no live situation") {
        "Nothing was said after the press"
    } else if r.contains("needs a request") {
        "That one needs a request typed in the window"
    } else if r.contains("nothing asked") {
        // 2026-09-29: a minute of talk with no question in it used to be
        // "answered" from whatever memory matched the noise.
        "No question was caught; say it and press again"
    } else if r.contains("no intent") {
        "Nothing to ask about in that moment"
    } else if r.contains("above the floor")
        || r.contains("composable")
        || r.contains("suppressed")
    {
        "Nothing in memory matched that"
    } else {
        "No answer for that"
    }
}

/// A press from the hotkey or the menu bar: live speech around the press,
/// the user's rules on top, the answer into the queue (so the banner shows it).
///
/// `kind` is "auto" for every press the user makes (2026-09-23): the key
/// and the menu bar are one gesture, and the assistant decides from what it
/// heard whether that was a question or something to do. The explicit kinds
/// are still reachable from the window.
/// The Press button of the study's window (2026-10-14): exactly what the
/// press key does, for a participant who clicks rather than types a chord --
/// a remote participant on Zoom remote control most of all.
#[tauri::command]
pub(crate) fn press_now(app: tauri::AppHandle) {
    hotkey_press(&app, "auto");
}

pub(crate) fn hotkey_press(app: &tauri::AppHandle, kind: &str) {
    let state = app.state::<AppState>();
    let settings = state.settings.lock().unwrap().clone();
    if !settings.press_can_hear() {
        // Live collects what is said after the press; with no audio
        // capture nothing can come, and waiting 45 s to say so helps no one.
        // (In the study's phase 1 the wizard answers and nothing is heard:
        // `press_can_hear` is true with every switch off.)
        //
        // Quietly (2026-09-23). This used to raise a banner telling the
        // user their microphone was off and to go and turn it on: a card
        // floating over their work to argue with a switch they had just
        // set themselves. The menu bar carries
        // the reason instead, greyed out on the press itself (tray.rs),
        // and the Home view shows the switches.
        banner_log("press ignored: no audio capture is on, so a live press would hear nothing");
        return;
    }
    let rules = std::fs::read_to_string(state.paths.rules()).unwrap_or_default();
    let body = json!({"kind": kind, "transcript": null, "request": null, "rules": rules, "render": "json"});
    let app = app.clone();
    std::thread::spawn(move || {
        banner_log(&format!("hotkey press ({})", body["kind"]));
        // Shown while it runs: the tray bounces, the banner says so (2026-09-27).
        let _pressing = crate::press::PressGuard::begin(&app);
        memory_pause(true);
        let sent = http_long().post(format!("{ASSISTANT}/press")).json(&body).send();
        memory_pause(false);
        match sent {
            Ok(r) => {
                banner_log(&format!("hotkey press answered {}", r.status()));
                if let Ok(v) = r.json::<Value>() {
                    if v["trace"]["ignored"].as_bool() == Some(true) {
                        // the study's press rules set it aside (2026-10-20): silently
                        banner_log(&format!("press set aside: {}", v["trace"]["reason"].as_str().unwrap_or("")));
                    } else if v["card"].is_null() {
                        let raw = v["trace"]["reason"].as_str().unwrap_or("").to_string();
                        banner_log(&format!("no card: {raw}"));
                        set_notice(&app, plain_reason(&raw));
                    }
                }
            }
            Err(e) => {
                banner_log(&format!("hotkey press failed: {e}"));
                set_notice(&app, "the assistant is not answering");
            }
        }
    });
}

/// Skip whatever card is live (the menu bar's Skip).
pub(crate) fn skip_live() {
    std::thread::spawn(|| {
        let client = http_long();
        let Ok(q) = client.get(format!("{ASSISTANT}/queue")).timeout(Duration::from_secs(10)).send().and_then(|r| r.json::<Value>()) else { return };
        let ids: Vec<String> = ["recall", "action"].iter().filter_map(|k| q.pointer(&format!("/{k}/live/surface_id")).and_then(|v| v.as_str()).map(|s| s.to_string())).collect();
        for id in ids {
            let _ = client.post(format!("{ASSISTANT}/dismiss")).timeout(Duration::from_secs(10)).json(&json!({"surface_id": id, "reason": "skip"})).send();
        }
    });
}

/// Ctrl+Option+Space is the press from any app.
pub(crate) fn register_hotkeys(app: &tauri::AppHandle, settings: &Settings) {
    use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut};
    let gs = app.global_shortcut();
    let _ = gs.unregister_all();
    // Whatever the user chose, or nothing when they cleared it. The
    // outcome is kept so Settings can say whether the combination took --
    // another app may already own it, and a hotkey that silently does
    // nothing is worse than one that says why (2026-09-23).
    // Study mode's chat and proactive conditions have no key: the tool under
    // test is the only way in. Everywhere else, the key the user chose.
    let name = if settings.press_key_on() { settings.hotkeys.press.trim().to_string() } else { String::new() };
    let outcome = if name.is_empty() {
        banner_log("hotkey: none set");
        None
    } else {
        match name.parse::<Shortcut>() {
            Ok(sc) => match gs.on_shortcut(sc, |app, _sc, event| {
                if event.state == tauri_plugin_global_shortcut::ShortcutState::Pressed {
                    hotkey_press(app, "auto");
                }
            }) {
                Ok(()) => {
                    banner_log(&format!("hotkey registered: {name}"));
                    None
                }
                Err(e) => {
                    banner_log(&format!("hotkey {name} not registered: {e}"));
                    Some(format!("{name} is not available — another app may already use it"))
                }
            },
            Err(e) => {
                banner_log(&format!("hotkey {name} unparseable: {e}"));
                Some(format!("{name} is not a combination macOS can register"))
            }
        }
    };
    *app.state::<AppState>().hotkey_error.lock().unwrap() = outcome;

    // The study's keys (2026-10-12), study mode only: the experimenter marks
    // the task from the keyboard, unseen by a participant who watches the
    // screen over a call. Ctrl+Alt+1/2/3 start T1/T2/T3 (ending the task
    // before), Ctrl+Alt+0 ends the current task, Ctrl+Alt+H holds or
    // releases unasked cards. Fixed combinations; registered after the press
    // key so a clash shows there, never on the press.
    if settings.study_condition().is_some() {
        for (combo, action) in STUDY_HOTKEYS {
            match combo.parse::<Shortcut>() {
                Ok(sc) => {
                    let result = gs.on_shortcut(sc, move |app, _sc, event| {
                        if event.state == tauri_plugin_global_shortcut::ShortcutState::Pressed {
                            study_hotkey(app, action);
                        }
                    });
                    match result {
                        Ok(()) => banner_log(&format!("study hotkey registered: {combo} = {action}")),
                        Err(e) => banner_log(&format!("study hotkey {combo} not registered: {e}")),
                    }
                }
                Err(e) => banner_log(&format!("study hotkey {combo} unparseable: {e}")),
            }
        }
    }
}

pub(crate) const STUDY_HOTKEYS: [(&str, &str); 5] = [
    ("Control+Alt+1", "T1"), ("Control+Alt+2", "T2"), ("Control+Alt+3", "T3"), ("Control+Alt+0", "end"), ("Control+Alt+H", "hold"),
];

/// The task marked by a study hotkey, so the next one ends it first.
static STUDY_TASK: std::sync::Mutex<Option<&'static str>> = std::sync::Mutex::new(None);
static STUDY_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What a study hotkey does: the task markers go to the control routes with
/// the wizard's token (needed when the wizard is on, ignored otherwise), the
/// hold toggles. Off the main thread; the outcome in the app log.
pub(crate) fn study_hotkey(app: &tauri::AppHandle, action: &'static str) {
    let token = app.state::<AppState>().settings.lock().unwrap().study.wizard_token.clone();
    std::thread::spawn(move || {
        let client = http_short();
        let post = |path: &str, body: Value| -> Result<u16, String> {
            client.post(format!("{ASSISTANT}{path}")).timeout(Duration::from_secs(5)).header("X-Wizard-Token", token.clone()).json(&body).send()
                .map(|r| r.status().as_u16()).map_err(|e| e.to_string())
        };
        // The task in progress, as the assistant knows it (2026-10-14): a task
        // started from the runner's buttons or the participant's page was
        // unknown to the app, and ⌃⌥0 answered "no task to end".
        let current = || -> Option<String> {
            client.get(format!("{ASSISTANT}/wizard/state")).timeout(Duration::from_secs(3)).header("X-Wizard-Token", token.clone()).send().ok()
                .and_then(|r| r.json::<Value>().ok())
                .and_then(|v| v.get("task").and_then(|t| t.as_str()).map(str::to_string))
                .or_else(|| STUDY_TASK.lock().unwrap().map(str::to_string))
        };
        let outcome = match action {
            "hold" => {
                let hold = !STUDY_HOLD.load(std::sync::atomic::Ordering::SeqCst);
                let r = post("/study/hold", json!({"hold": hold, "source": "manual"}));
                if r.is_ok() { STUDY_HOLD.store(hold, std::sync::atomic::Ordering::SeqCst); }
                r.map(|s| format!("hold {hold}: {s}"))
            }
            "end" => {
                STUDY_TASK.lock().unwrap().take();
                match current() {
                    Some(t) => post("/wizard/task", json!({"task": t, "action": "end"})).map(|s| format!("{t} end: {s}")),
                    None => Ok("no task to end".into()),
                }
            }
            task => {
                if let Some(p) = current().filter(|p| p != task) {
                    let _ = post("/wizard/task", json!({"task": p, "action": "end"}));
                }
                STUDY_TASK.lock().unwrap().replace(task);
                post("/wizard/task", json!({"task": task, "action": "start"})).map(|s| format!("{task} start: {s}"))
            }
        };
        match outcome {
            Ok(what) => crate::state::app_log(&format!("study hotkey: {what}")),
            Err(e) => crate::state::app_log(&format!("study hotkey {action} failed: {e}")),
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The study's five combinations must register, or the experimenter's
    /// markers silently do nothing in a session (2026-10-12).
    #[test]
    fn the_study_hotkeys_are_combinations_macos_can_register() {
        use tauri_plugin_global_shortcut::Shortcut;
        for (combo, action) in STUDY_HOTKEYS {
            assert!(combo.parse::<Shortcut>().is_ok(), "{combo} ({action})");
        }
        assert_eq!(STUDY_HOTKEYS.iter().filter(|(_, a)| a.starts_with('T')).count(), 3);
    }

    /// The banner speaks to whoever pressed the button, not to whoever
    /// wrote the pipeline (2026-09-23).
    #[test]
    fn a_press_that_found_nothing_says_so_in_plain_words() {
        use crate::hotkeys::plain_reason;
        assert_eq!(
            plain_reason("nothing said within 45 s of the press"),
            "Nothing was said after the press"
        );
        assert_eq!(
            plain_reason("memory returned nothing above the floor"),
            "Nothing in memory matched that"
        );
        assert_eq!(
            plain_reason("nothing composable from the kept candidates"),
            "Nothing in memory matched that"
        );
        assert_eq!(plain_reason("nothing captured yesterday"), "Nothing was captured in that time");
        assert_eq!(plain_reason("the summary could not be written (no reply)"), "The summary could not be made; try again");
        assert_eq!(plain_reason("the words could not be read from capture (before the press)"), "Your words could not be read yet; press again");
        assert_eq!(plain_reason("transcription did not finish within 45 s (said to the card)"), "Transcription did not finish; try again");
        assert_eq!(plain_reason("capture produced no audio for the seconds before the press"), "Capture recorded no audio for that moment");
        assert_eq!(plain_reason("every candidate was suppressed"), "Nothing in memory matched that");
        assert_eq!(plain_reason("nothing asked in the minute"), "No question was caught; say it and press again");
        assert_eq!(plain_reason("an action press needs a request"), "That one needs a request typed in the window");
        // Anything the pipeline learns to say later still reads as English.
        assert_eq!(plain_reason("some future internal phrasing"), "No answer for that");
        assert_eq!(plain_reason(""), "No answer for that");
    }
}
