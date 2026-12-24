//! proninv: the thesis assistant as one macOS app.
//!
//! Everything runs as children of this process under `supervisor.rs`
//! (Ollama, memory-api, the assistant, screenpipe and the capture chain),
//! from the binaries and the Python runtime inside the bundle
//! (`paths.rs`). The user's switches (`settings.rs`) decide what runs
//! (`services::desired`); a flip is: save, reconcile. The page is
//! `ui/index.html`; every command in the modules below is what a control on it calls.
//! The banner window (`ui/banner.html`) shows the assistant's cards; a
//! press comes from the page, the hotkey, or the menu bar.

use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod capture_truth;
mod hotkeys;
mod logs;
mod paths;
mod permissions;
mod press;
mod process;
mod rules;
mod services;
mod settings;
mod skills;
mod state;
mod status;
mod supervisor;
mod tray;

use tauri::{Emitter, Manager, State};

use hotkeys::{hotkey_press, register_hotkeys, skip_live};
use paths::Paths;
use permissions::{ask_microphone_at_launch, refresh_audio, screen_permission};
use press::watch_banner;
use process::{reconcile, save_settings, supervise, sync_audio, sync_vision, sync_writer_mode, sync_writing};
use settings::{Credentials, Settings};
use state::{app_log, banner_log, start_refresher, AppState, StatusCache, SETTINGS_EVENT, STATE_EVENT};
use supervisor::Supervisor;

/// Page-side errors of the banner, into the same log.
#[tauri::command]
fn log_line(line: String) {
    banner_log(&format!("page: {line}"));
}

/// The window, from the menu bar or a banner: the app becomes a regular
/// app (Dock, Cmd+Tab) while it is shown, an accessory again when hidden.
fn show_main(app: &tauri::AppHandle) {
    let _ = app.set_activation_policy(tauri::ActivationPolicy::Regular);
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

fn hide_main(app: &tauri::AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.hide();
    }
    let _ = app.set_activation_policy(tauri::ActivationPolicy::Accessory);
}

/// The expand arrow on a banner: bring the main window forward.
#[tauri::command]
fn focus_main(app: tauri::AppHandle) {
    show_main(&app);
}

/// A view to open in the window (the tray's Settings…).
#[tauri::command]
fn pending_view(state: State<'_, AppState>) -> Option<String> {
    state.pending_view.lock().unwrap().take()
}

/// A menu click runs on the main thread: the reconcile (probes, a spawn) goes to a thread.
fn reconcile_later(app: &tauri::AppHandle) {
    let app = app.clone();
    std::thread::spawn(move || reconcile(&app));
}

fn on_tray(app: &tauri::AppHandle, id: &str) {
    let state = app.state::<AppState>();
    match id {
        "press" => hotkey_press(app, "auto"),
        "next" => hotkey_press(app, "auto"),
        "skip" => skip_live(),
        "open" => show_main(app),
        "settings" => {
            *state.pending_view.lock().unwrap() = Some("settings".into());
            show_main(app);
            let _ = app.emit("proninv://view", "settings");
        }
        "logs" => {
            let _ = Command::new("/usr/bin/open").arg(state.paths.logs()).status();
        }
        "quit" => app.exit(0),
        "writing" => {
            let mut settings = state.settings.lock().unwrap().clone();
            settings.memory.writing = !settings.memory.writing;
            if save_settings(&state, &settings).is_ok() {
                let _ = app.emit(SETTINGS_EVENT, &settings);
                let app = app.clone();
                std::thread::spawn(move || { sync_writing(&app.state::<AppState>()); sync_writer_mode(&app.state::<AppState>()); reconcile(&app); });
            }
        }
        other => {
            if let Some(part) = other.strip_prefix("capture:") {
                let mut settings = state.settings.lock().unwrap().clone();
                match part {
                    "screen" => settings.capture.screen = !settings.capture.screen,
                    "audio_mic" => settings.capture.audio_mic = !settings.capture.audio_mic,
                    "audio_system" => settings.capture.audio_system = !settings.capture.audio_system,
                    _ => return,
                }
                if settings.capture.audio_mic || settings.capture.audio_system {
                    refresh_audio(&state);
                }
                if save_settings(&state, &settings).is_ok() {
                    let _ = app.emit(SETTINGS_EVENT, &settings);
                    reconcile_later(app);
                }
            }
        }
    }
}

// ---- lifecycle -------------------------------------------------------------------------

/// A SIGTERM or SIGINT (a `kill`, a logout, a script) must not orphan the
/// services: the handler only raises a flag; the ticker sees it and asks
/// the app to exit, which runs the teardown like Quit does.
static EXIT_REQUESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn on_signal(_sig: i32) {
    EXIT_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
}

fn install_signal_handlers() {
    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    unsafe {
        signal(15, on_signal); // SIGTERM
        signal(2, on_signal); // SIGINT
        signal(1, on_signal); // SIGHUP
    }
}

/// The supervisor's clock: one tick a second (the probes run with the
/// lock released), the process states into the cache, state to the page
/// on change, memory-api's writing switch kept in step.
fn start_ticker(app: tauri::AppHandle) {
    std::thread::spawn(move || {
    let mut ticks: u64 = 0;
    loop {
        std::thread::sleep(Duration::from_secs(1));
        ticks += 1;
        if EXIT_REQUESTED.swap(false, std::sync::atomic::Ordering::SeqCst) {
            app_log("proninv: signal received, exiting");
            app.exit(0);
            continue;
        }
        // A heartbeat every five minutes. On 2026-09-24 the app and every
        // service it runs stopped in the same second at 15:02 with no exit
        // line, no crash report and no sleep event; the log could not even
        // say whether the app was alive at 15:01. Now the last heartbeat
        // bounds the time of death to five minutes, and says what was
        // running.
        if ticks % 300 == 0 {
            let states = app.state::<AppState>().cache.lock().unwrap().processes.clone();
            let running: Vec<String> = states.iter().map(|p| format!("{}={:?}", p.id, p.phase)).collect();
            app_log(&format!("proninv: alive ({} min), services: {}", ticks / 60, running.join(" ")));
        }
        watch_banner(&app);
        let state = app.state::<AppState>();
        let (changed, states) = supervise(&state, None, Instant::now());
        if changed {
            let _ = app.emit(STATE_EVENT, &states);
            *state.writing_posted.lock().unwrap() = None;
            *state.writer_mode_posted.lock().unwrap() = None;
            // A restarted screenpipe records what its argv asked for again,
            // so the audio switches are posted afresh.
            *state.audio_posted.lock().unwrap() = None;
            *state.vision_posted.lock().unwrap() = None;
            let settings = state.settings.lock().unwrap().clone();
            tray::refresh(&app, &settings, &states);
        }
        sync_writing(&state);
        sync_writer_mode(&state);
        sync_audio(&state);
        sync_vision(&state);
    }
    });
}

fn seed_rules(paths: &Paths) {
    let path = paths.rules();
    if path.exists() {
        return;
    }
    let starter = "quiet during meetings\n";
    match std::fs::write(&path, starter) {
        Ok(()) => app_log("seed: rules.md written with \"quiet during meetings\""),
        Err(e) => app_log(&format!("seed: could not write rules.md: {e}")),
    }
}

/// Development only: without a credentials.env, take the AZURE_* lines from
/// the repository's .env so the press works out of the box. A bundle has no
/// repository next to it and skips this.
/// The rules a first run starts with: quiet during meetings.
///
/// 2026-09-23: the file was not created at all, so `quiet_apps("")` was
/// empty and a card could slide over a live video call -- the most
/// invasive thing the app could do, and the one nobody would forgive.
/// Seeded rather than hard-coded so it stays the user's to change: the
/// line is right there in Settings › Rules, and deleting it is how you
/// say you want the banner during calls. Only written when there is no
/// file, so it never overwrites what someone wrote.
fn seed_dev_credentials(paths: &Paths) {
    if paths.credentials().exists() || paths.resource("python").map(|p| !p.starts_with(env!("CARGO_MANIFEST_DIR"))).unwrap_or(false) {
        return;
    }
    let env = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.env");
    let Ok(text) = std::fs::read_to_string(&env) else { return };
    let all = Credentials::parse(&text);
    let mut c = Credentials::default();
    for (k, v) in all.lines {
        if k.starts_with("AZURE_") {
            c.set(&k, &v);
        }
    }
    if c.has_azure() {
        match c.save(&paths.credentials()) {
            Ok(()) => app_log("credentials.env seeded from the repository .env (development)"),
            Err(e) => app_log(&format!("could not seed credentials: {e}")),
        }
    }
}

/// Stop everything, in reverse stage order, waiting up to 15 s.
fn teardown(app: &tauri::AppHandle) {
    let state = app.state::<AppState>();
    let sup = state.supervisor.clone();
    sup.lock().unwrap().stop_all(Instant::now());
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        {
            let mut s = sup.lock().unwrap();
            s.tick(Instant::now());
            if s.all_stopped() {
                break;
            }
        }
        if Instant::now() > deadline {
            sup.lock().unwrap().kill_all();
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    app_log("proninv: services stopped");
}

pub fn run() {
    tauri::Builder::default()
        // one proninv at a time: a second launch just brings the window forward
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if press::banner_touched_recently() {
                app_log("second launch ignored: right after a banner click");
            } else {
                app_log("second launch: showing the window");
                show_main(app);
            }
        }))
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .setup(|app| {
            let paths = Paths::from_app(app.handle());
            match paths.seed() {
                Ok(r) => app_log(&format!("seed: {}", serde_json::to_string(&r).unwrap_or_default())),
                Err(e) => app_log(&format!("seed failed: {e}")),
            }
            seed_rules(&paths);
            seed_dev_credentials(&paths);
            let support = paths.support().to_string_lossy().into_owned();
            for (id, pid) in supervisor::reap_orphans(&paths.logs(), &[&support, "Contents/Resources/python", "Contents/MacOS/screenpipe", "dist/python/bin"]) {
                app_log(&format!("stopped an orphaned {id} (pid {pid}) from a previous run"));
            }
            let settings = Settings::load(&paths.settings());
            let supervisor = Supervisor::new(Box::new(supervisor::OsSpawner), Box::new(supervisor::HttpProbe), paths.logs());
            let cache = StatusCache::new(&paths);
            app.manage(AppState {
                cache: Mutex::new(cache),
                paths,
                settings: Mutex::new(settings.clone()),
                supervisor: Arc::new(Mutex::new(supervisor)),
                audio: Mutex::new((None, None, vec![])),
                writing_posted: Mutex::new(None),
                writer_mode_posted: Mutex::new(None),
                audio_posted: Mutex::new(None),
                vision_posted: Mutex::new(None),
                pending_view: Mutex::new(None),
                pull_cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                notice: Mutex::new(None),
                hotkey_error: Mutex::new(None),
                pressing: std::sync::atomic::AtomicU32::new(0),
                pressing_since: Mutex::new(None),
                capture_changed_ms: std::sync::atomic::AtomicU64::new(state::epoch_ms()),
            });
            install_signal_handlers();
            // A panic anywhere (a poisoned lock, an unwrap) used to end
            // the process with the message on a stderr nobody keeps.
            std::panic::set_hook(Box::new(|info| {
                app_log(&format!("proninv: PANIC {info}"));
            }));
            app_log(&format!(
                "proninv: started v{} pid {}",
                env!("CARGO_PKG_VERSION"),
                std::process::id()
            ));
            refresh_audio(&app.state::<AppState>());
            let _ = app.set_activation_policy(tauri::ActivationPolicy::Accessory);
            tray::build(app.handle(), &settings, &[], on_tray)?;
            register_hotkeys(app.handle(), &settings);
            // Screen capture is on but this build has no grant yet (first
            // launch, or a rebuild with a new signature): ask now, in the
            // app's own name, before screenpipe fails without it.
            if settings.capture.screen && screen_permission(false) == "denied" {
                app_log("screen recording not granted to this build; asking");
                let _ = screen_permission(true);
            }
            // The same for the microphone, and for the same reason: ask once,
            // here, before the supervisor starts screenpipe (which would
            // otherwise ask again and block its own start for two minutes).
            ask_microphone_at_launch(&app.state::<AppState>().paths, &settings);
            // the first reconcile spawns the services: off the main thread,
            // the window opens at once and the ticker keeps things in step
            let first = app.handle().clone();
            std::thread::spawn(move || reconcile(&first));
            start_ticker(app.handle().clone());
            start_refresher(app.handle().clone());
            let probe = app.handle().clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(4));
                match probe.get_webview_window("banner") {
                    Some(w) => { let _ = w.eval("try { window.__TAURI__.core.invoke('log_line', { line: 'probe: the banner page runs, bridge present' }); } catch (e) {}"); banner_log("banner window exists; probe sent"); }
                    None => banner_log("banner window MISSING at launch"),
                }
            });
            // The window opens at launch; closing it keeps proninv in the menu bar.
            // PRONINV_HEADLESS=1 keeps it shut: the bundle smoke and the capture
            // test run this same app against a throwaway support dir, and their
            // empty window landing on the user's screen looked exactly like the
            // real app having lost its settings (2026-09-23).
            if std::env::var("PRONINV_HEADLESS").ok().as_deref() != Some("1") {
                show_main(app.handle());
            } else {
                app_log("headless: the window stays shut (PRONINV_HEADLESS=1)");
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            status::status, status::set_capture, status::set_writing, status::set_models, status::settings_get, status::settings_set, status::credentials_get, status::credentials_set, status::credentials_clear,
            status::ollama_models, status::ollama_pull, status::ollama_cancel_pull, status::model_choices, status::process_restart, status::process_logs, status::open_logs_folder, permissions::permission_check, permissions::permission_request, permissions::open_privacy_settings, permissions::audio_devices,
            press::press, press::skip, press::rate, status::study_wizard_url, press::host_skills, press::needed, press::execute, press::queue, press::capabilities, press::banner_place, press::banner_beat, press::press_state, press::chat, focus_main, log_line, rules::rules_get, rules::rules_set, hotkeys::hotkey_set, hotkeys::hotkey_state, hotkeys::press_now, rules::quiet_now, pending_view, state::banner_notice, process::write_now
        ])
        .on_window_event(|window, event| {
            // The main window hides instead of closing: capture goes on in the background.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if window.label() == "main" {
                    api.prevent_close();
                    hide_main(&window.app_handle().clone());
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("proninv could not start")
        .run(|app, event| match event {
            tauri::RunEvent::Reopen { has_visible_windows, .. } => {
                if press::banner_touched_recently() {
                    app_log(&format!("reopen ignored: a banner click activated proninv (visible windows: {has_visible_windows})"));
                } else {
                    app_log("reopen: showing the window");
                    show_main(app);
                }
            }
            tauri::RunEvent::ExitRequested { code, .. } => {
                app_log(&format!("proninv: exit requested (code {code:?})"));
                teardown(app)
            }
            tauri::RunEvent::Exit => app_log("proninv: exited"),
            _ => {}
        });
}
