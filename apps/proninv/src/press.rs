//! The press and the banner: the press command, the queue, the banner
//! window's placement and watchdog, and the action commands a card ends in.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use std::sync::atomic::Ordering;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{Emitter, Manager};

use crate::hotkeys::{memory_pause, plain_reason};
use crate::skills;
use crate::state::{banner_log, http_long, http_short, set_notice, AppState, ASSISTANT, PRESS_EVENT};
use crate::tray;

// ---- press ------------------------------------------------------------------------------

#[derive(Deserialize)]
pub(crate) struct PressArgs {
    pub(crate) kind: String,
    pub(crate) transcript: Option<String>,
    pub(crate) request: Option<String>,
    pub(crate) app_name: Option<String>,
    pub(crate) window_name: Option<String>,
    pub(crate) render: Option<String>,
    pub(crate) rules: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct ChatArgs {
    pub(crate) message: String,
    pub(crate) rules: Option<String>,
}

/// Study mode's chat tool: one typed message, answered by the same assistant
/// a press reaches (`POST /chat`). No banner notice: the reply is shown in
/// the chat itself.
#[tauri::command]
pub(crate) async fn chat(app: tauri::AppHandle, args: ChatArgs) -> Result<Pressed, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let _pressing = PressGuard::begin(&app);
        // The standing rules (rules.md), as the hotkey sends them, unless the
        // caller gave its own.
        let rules = args.rules.or_else(|| std::fs::read_to_string(app.state::<AppState>().paths.rules()).ok());
        let body = json!({"message": args.message, "rules": rules, "render": "json"});
        let started = Instant::now();
        memory_pause(true);
        let sent = http_long().post(format!("{ASSISTANT}/chat")).json(&body).send();
        memory_pause(false);
        let resp = sent.map_err(|e| format!("the assistant did not answer on {ASSISTANT}: {e}"))?;
        let status = resp.status();
        let text = resp.text().map_err(|e| e.to_string())?;
        let mut response: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({"status": status.as_u16(), "body": text}));
        if response["card"].is_null() {
            // The same plain words the banner uses for a press with no card.
            let raw = response["trace"]["reason"].as_str().unwrap_or("").to_string();
            // (a chat has no key to press: the press wording is reworded)
            let plain = plain_reason(&raw);
            response["plain"] = json!(if plain.contains("press again") || plain.contains("after the press") { "I did not find a request in that; try other words" } else { plain });
        }
        Ok(Pressed { elapsed_ms: started.elapsed().as_millis(), response })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize)]
pub(crate) struct Pressed {
    pub(crate) elapsed_ms: u128,
    pub(crate) response: Value,
}

/// One press: the assistant answers over the memory for the given context
/// (a scripted course moment, or the live capture when the fields are
/// empty). On the recall path pressing again is the next answer for the
/// same moment; on the action path it is a new request.
#[tauri::command]
pub(crate) async fn press(app: tauri::AppHandle, args: PressArgs) -> Result<Pressed, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let _pressing = PressGuard::begin(&app);
        let body = json!({
            "kind": args.kind,
            "transcript": args.transcript,
            "request": args.request,
            "app_name": args.app_name,
            "window_name": args.window_name,
            "render": args.render,
            "rules": args.rules,
        });
        let client = http_long();
        let started = Instant::now();
        memory_pause(true);
        let sent = client.post(format!("{ASSISTANT}/press")).json(&body).send();
        memory_pause(false);
        let resp = sent.map_err(|e| format!("the assistant did not answer on {ASSISTANT}: {e}"))?;
        let status = resp.status();
        let text = resp.text().map_err(|e| e.to_string())?;
        let response: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({"status": status.as_u16(), "body": text}));
        // A press that answered without a card says why on the banner, the
        // way the hotkey path always did; before this the banner's Regenerate
        // silently kept the old card (2026-09-27).
        if status.is_success() && response.get("trace").is_some() && response["card"].is_null() {
            let raw = response["trace"]["reason"].as_str().unwrap_or("").to_string();
            banner_log(&format!("press: no card: {raw}"));
            set_notice(&app, plain_reason(&raw));
        }
        Ok(Pressed { elapsed_ms: started.elapsed().as_millis(), response })
    })
    .await
    .map_err(|e| e.to_string())?
}

// ---- the press, shown -------------------------------------------------------------------

/// Held for as long as a press is in flight, on every path (hotkey,
/// tray, window, banner Regenerate). Begin counts it, emits `PRESS_EVENT` and
/// starts the tray bounce when it is the first; Drop counts it down and,
/// when it was the last, emits again and lets the bounce stop -- on an
/// error or a panic too, so the icon never bounces for a press that died.
pub(crate) struct PressGuard {
    app: tauri::AppHandle,
}

impl PressGuard {
    pub(crate) fn begin(app: &tauri::AppHandle) -> PressGuard {
        let state = app.state::<AppState>();
        let before = state.pressing.fetch_add(1, Ordering::SeqCst);
        if before == 0 {
            *state.pressing_since.lock().unwrap() = Some(Instant::now());
            let _ = app.emit(PRESS_EVENT, press_payload(1, Some(Instant::now())));
            start_bounce(app.clone());
        }
        PressGuard { app: app.clone() }
    }
}

impl Drop for PressGuard {
    fn drop(&mut self) {
        let state = self.app.state::<AppState>();
        let now = state.pressing.fetch_sub(1, Ordering::SeqCst).saturating_sub(1);
        if now == 0 {
            *state.pressing_since.lock().unwrap() = None;
            let _ = self.app.emit(PRESS_EVENT, press_payload(0, None));
        }
    }
}

/// How many presses are in flight and since when -- read and released
/// before any await (a lock guard must not cross one).
fn press_snapshot(app: &tauri::AppHandle) -> (u32, Option<Instant>) {
    let state = app.state::<AppState>();
    let count = state.pressing.load(Ordering::SeqCst);
    let since = *state.pressing_since.lock().unwrap();
    (count, since)
}

/// The event's and `press_state`'s payload: whether a press is in flight
/// and for how long, in ms.
pub(crate) fn press_payload(count: u32, since: Option<Instant>) -> Value {
    json!({
        "pressing": count > 0,
        "since_ms": since.map(|s| s.elapsed().as_millis() as u64).unwrap_or(0),
    })
}

/// The menu-bar icon bounces while a press is in flight: one thread per
/// run of presses, a frame every `BOUNCE_FRAME_MS` through the atomic
/// `set_icon_with_as_template` (the separate icon + template pair flickers
/// on macOS). It restores the ordinary icon once the last press has ended.
fn start_bounce(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let mut i: u8 = 0;
        loop {
            let state = app.state::<AppState>();
            if state.pressing.load(Ordering::SeqCst) == 0 {
                break;
            }
            if let Some(t) = app.tray_by_id(tray::TRAY_ID) {
                let _ = t.set_icon_with_as_template(Some(tray::bounce_frames()[i as usize].clone()), true);
            }
            i = (i + 1) % tray::BOUNCE_FRAMES;
            std::thread::sleep(Duration::from_millis(tray::BOUNCE_FRAME_MS));
        }
        let state = app.state::<AppState>();
        let settings = state.settings.lock().unwrap().clone();
        let procs = state.cache.lock().unwrap().processes.clone();
        tray::refresh(&app, &settings, &procs);
    });
}

/// Whether a press is in flight, since when, and -- asked of the assistant
/// only then -- which phase: `listening` (the press window collects) or
/// `thinking` (the spine runs). The banner polls this every second.
#[tauri::command]
pub(crate) async fn press_state(app: tauri::AppHandle) -> Result<Value, String> {
    let (count, since) = press_snapshot(&app);
    let mut payload = press_payload(count, since);
    if count > 0 {
        let phase = tauri::async_runtime::spawn_blocking(move || {
            http_short().get(format!("{ASSISTANT}/press/phase")).timeout(Duration::from_secs(1)).send().ok()
                .and_then(|r| r.json::<Value>().ok())
                .and_then(|v| v["phase"].as_str().map(|s| s.to_string()))
        })
        .await
        .ok()
        .flatten();
        payload["phase"] = phase.map(Value::String).unwrap_or(Value::Null);
    }
    Ok(payload)
}

/// The assistant's queue: what is live and what waits, per path. The
/// banner window reads it every second.
#[tauri::command]
pub(crate) async fn queue() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || http_short().get(format!("{ASSISTANT}/queue")).timeout(Duration::from_secs(5)).send().map_err(|e| e.to_string())?.json::<Value>().map_err(|e| e.to_string()))
        .await
        .map_err(|e| e.to_string())?
}

/// The presentation contract (`GET /capabilities`): how each capability's
/// draft is shown, edited and approved. The card (ui/card.js) asks once,
/// keeps it, and checks the reply itself: anything that is not a description
/// leaves its cards on plain fields, and is logged.
#[tauri::command]
pub(crate) async fn capabilities() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || http_short().get(format!("{ASSISTANT}/capabilities")).timeout(Duration::from_secs(5)).send().map_err(|e| e.to_string())?.json::<Value>().map_err(|e| e.to_string()))
        .await
        .map_err(|e| e.to_string())?
}

/// The banner page polls the queue itself; this is the watchdog for the
/// case seen 2026-09-20 (a proposal live in the queue, no banner, nothing
/// in the banner log at all): a card live for three seconds with the
/// window still hidden gets the page reloaded, and the log says so. It
/// reads the refresher's queue snapshot: no second `/queue` poll.
pub(crate) static BANNER_HIDDEN_WITH_CARD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// When the person last clicked the banner or it left the screen. Clicking a
/// banner button activates proninv; the banner then hides, and macOS calls
/// that an activation with no window and asks the app to reopen -- which
/// showed the main window nobody had opened (2026-09-29: "it closes
/// the notification and tries to open proninv back"). A reopen this soon
/// after is the banner's, not the person's.
static BANNER_TOUCHED: Mutex<Option<Instant>> = Mutex::new(None);

pub(crate) fn touch_banner() {
    *BANNER_TOUCHED.lock().unwrap() = Some(Instant::now());
}

pub(crate) fn banner_touched_recently() -> bool {
    banner_recent(*BANNER_TOUCHED.lock().unwrap(), Instant::now())
}

/// Pure, for the test: within four seconds of the last banner touch.
pub(crate) fn banner_recent(touched: Option<Instant>, now: Instant) -> bool {
    touched.map(|t| now.saturating_duration_since(t) < Duration::from_secs(4)).unwrap_or(false)
}

/// The banner page's last poll (`banner_beat`, once a second). The watchdog
/// reloads a page that stopped, never one that is running: a running page
/// that hides a live card does so on purpose (the person closed it, or it
/// waits on a Confirm). 2026-09-29: a refused "Open in Mail" hid its card,
/// the watchdog reloaded the page, the reload forgot the hide, and the card
/// and its error took turns on screen without end.
static BANNER_BEAT: Mutex<Option<Instant>> = Mutex::new(None);

#[tauri::command]
pub(crate) fn banner_beat() {
    *BANNER_BEAT.lock().unwrap() = Some(Instant::now());
}

/// Pure, for the test: the page has polled within the last five seconds.
pub(crate) fn page_alive(beat: Option<Instant>, now: Instant) -> bool {
    beat.map(|t| now.saturating_duration_since(t) < Duration::from_secs(5)).unwrap_or(false)
}

/// Is a card live in a queue snapshot?
pub(crate) fn queue_has_live(q: &Value) -> bool {
    ["recall", "action"].iter().any(|k| !q[k]["live"].is_null())
}

pub(crate) fn watch_banner(app: &tauri::AppHandle) {
    let Some(w) = app.get_webview_window("banner") else { return };
    if w.is_visible().unwrap_or(false) {
        BANNER_HIDDEN_WITH_CARD.store(0, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let live = app.state::<AppState>().cache.lock().unwrap().queue.as_ref().map(queue_has_live).unwrap_or(false);
    if live && app.state::<AppState>().settings.lock().unwrap().study_condition() == Some("proactive") {
        // Study mode, proactive: a card nobody pressed for has no press event to
        // wake the hidden page (its timers are throttled while hidden; the live
        // session of 2026-10-05 waited for the reload below). Asked to look now.
        let _ = w.eval("try { refresh(); } catch (e) {}");
    }
    if !live || page_alive(*BANNER_BEAT.lock().unwrap(), Instant::now()) {
        BANNER_HIDDEN_WITH_CARD.store(0, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let n = BANNER_HIDDEN_WITH_CARD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 3 {
        banner_log("watchdog: a card is live, the banner is hidden and the page stopped polling; probing and reloading it");
        let _ = w.eval("try { window.__TAURI__.core.invoke('log_line', { line: 'probe: the banner page runs, bridge present' }); } catch (e) {}");
        let _ = w.eval("setTimeout(() => location.reload(), 500)");
    }
}

/// A window's logical geometry: (width, height, x, y).
pub(crate) type Geometry = (f64, f64, f64, f64);

/// Whether `banner_place` must resize and/or move: a change under a pixel
/// is none (each `set_size`/`set_position` recaptures the backdrop blur,
/// which is the per-second shimmer this avoids).
pub(crate) fn banner_moves(current: Option<Geometry>, target: Geometry) -> (bool, bool) {
    let Some((w, h, x, y)) = current else { return (true, true) };
    let differs = |a: f64, b: f64| (a - b).abs() >= 1.0;
    (differs(w, target.0) || differs(h, target.1), differs(x, target.2) || differs(y, target.3))
}

/// The banner's work area as (right edge, top under the menu bar, bottom
/// above a bottom Dock), asked of the system at most every 5 s.
///
/// `visibleFrame` is not enough: measured on macOS 27 with the Dock on the
/// right and not hidden, it is the full screen width -- the OS reserves
/// nothing for a side Dock -- so a banner pinned to its right edge sat on
/// the Dock (2026-09-27: "it is on the dock!"). The Dock's own
/// preferences say where it is and how big, so the area is the smaller of
/// what the system reports and what `dock_reserve` keeps back.
pub(crate) fn banner_work_area(app: &tauri::AppHandle) -> (f64, f64, f64) {
    static AREA: Mutex<Option<(Instant, (f64, f64, f64))>> = Mutex::new(None);
    let mut slot = AREA.lock().unwrap();
    if let Some((at, area)) = *slot {
        if at.elapsed() < Duration::from_secs(5) {
            return area;
        }
    }
    // The display with the menu bar -- where the tray icon is, and the one
    // the Dock and the reserve below are about. Not the main window's
    // display (2026-09-28: with an external monitor to the left, the banner
    // was placed on it, at right=-67, with the built-in display's Dock
    // subtracted from a screen that has none).
    let monitor = app.primary_monitor().ok().flatten()
        .or_else(|| app.get_webview_window("main").and_then(|m| m.current_monitor().ok().flatten()));
    let (orientation, tilesize, autohide) = dock_prefs();
    let reserve = dock_reserve(&orientation, tilesize, autohide);
    let area = match monitor {
        Some(m) => {
            let scale = m.scale_factor();
            let screen_pos = m.position().to_logical::<f64>(scale);
            let screen_size = m.size().to_logical::<f64>(scale);
            let area = m.work_area();
            let pos = area.position.to_logical::<f64>(scale);
            let size = area.size.to_logical::<f64>(scale);
            area_within((screen_pos.x, screen_pos.y, screen_size.width, screen_size.height), (pos.x, pos.y, size.width, size.height), reserve)
        }
        None => (1440.0 - reserve.0, 36.0, 900.0 - reserve.1),
    };
    if slot.map(|(_, was)| was) != Some(area) {
        banner_log(&format!("banner area: right={:.0} top={:.0} bottom={:.0} dock={orientation}/{tilesize:.0}{}", area.0, area.1, area.2, if autohide { " hidden" } else { "" }));
    }
    *slot = Some((Instant::now(), area));
    area
}

/// (right edge, top, bottom) of the banner's area on one display: the
/// smaller of what the system calls visible and the screen less the Dock's
/// reserve. Rects are (x, y, width, height) in points.
pub(crate) fn area_within(screen: (f64, f64, f64, f64), visible: (f64, f64, f64, f64), reserve: (f64, f64)) -> (f64, f64, f64) {
    let right = (visible.0 + visible.2).min(screen.0 + screen.2 - reserve.0);
    let bottom = (visible.1 + visible.3).min(screen.1 + screen.3 - reserve.1);
    (right, visible.1 + 12.0, bottom)
}

/// How much of the screen the Dock keeps, as (right, bottom), from its
/// orientation, tile size and auto-hide. A hidden Dock keeps nothing (it
/// slides over whatever is there). A `left` Dock keeps nothing on the
/// right. The 20 pt is the Dock's own padding around its tiles at this
/// size -- a calibration constant, checked once against a screenshot.
pub(crate) fn dock_reserve(orientation: &str, tilesize: f64, autohide: bool) -> (f64, f64) {
    if autohide {
        return (0.0, 0.0);
    }
    let strip = tilesize.max(16.0) + DOCK_PADDING;
    match orientation {
        "right" => (strip, 0.0),
        "bottom" => (0.0, strip),
        _ => (0.0, 0.0),
    }
}

/// The Dock's padding around its tiles, in points.
const DOCK_PADDING: f64 = 20.0;

/// The Dock's own preferences: (orientation, tile size, auto-hide).
/// `defaults read` is a few milliseconds and runs only when the 5 s cache
/// of `banner_work_area` expires; a read that fails (a fresh account with
/// no `com.apple.dock` keys yet) means the stock bottom Dock.
fn dock_prefs() -> (String, f64, bool) {
    let read = |key: &str| -> Option<String> {
        let out = std::process::Command::new("/usr/bin/defaults").args(["read", "com.apple.dock", key]).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let orientation = read("orientation").unwrap_or_else(|| "bottom".to_string());
    let tilesize = read("tilesize").and_then(|v| v.parse::<f64>().ok()).unwrap_or(48.0);
    let autohide = read("autohide").map(|v| v == "1").unwrap_or(false);
    (orientation, tilesize, autohide)
}


/// `alwaysOnTop` is NSFloatingWindowLevel (3), which is BELOW the Dock (20):
/// with the Dock on the right the banner slid under it (2026-09-27). The
/// status level (25) is what menu-bar apps use for exactly this. Raw
/// objc_msgSend, cast to its real signature (a variadic call would put the
/// level on the stack on arm64 and the window would read garbage).
pub(crate) fn raise_above_dock(w: &tauri::WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::c_void;
        #[link(name = "objc")]
        extern "C" {
            fn sel_registerName(name: *const std::os::raw::c_char) -> *const c_void;
            fn objc_msgSend();
        }
        let Ok(ns) = w.ns_window() else { return };
        let ns_addr = ns as usize;   // a raw pointer is not Send; the address is
        let handle = w.clone();
        let _ = handle.run_on_main_thread(move || unsafe {
            let sel = sel_registerName(c"setLevel:".as_ptr());
            let set_level: unsafe extern "C" fn(*mut c_void, *const c_void, i64) = std::mem::transmute(objc_msgSend as *const c_void);
            set_level(ns_addr as *mut c_void, sel, 25); // NSStatusWindowLevel
        });
    }
    #[cfg(not(target_os = "macos"))]
    let _ = w;
}

/// Size the banner to its content and pin it to the top-right corner of
/// the main screen, under the menu bar and clear of the Dock on any side;
/// hide it when there is nothing to show. It never takes focus: the user
/// is talking or working elsewhere.
#[tauri::command]
pub(crate) fn banner_place(app: tauri::AppHandle, height: f64, visible: bool) -> Result<(), String> {
    if !visible {
        touch_banner();
    }
    let Some(w) = app.get_webview_window("banner") else {
        banner_log("banner window not found");
        return Ok(());
    };
    let was_visible = w.is_visible().unwrap_or(false);
    if visible != was_visible {
        banner_log(&format!("banner {} (height {height})", if visible { "shown" } else { "hidden" }));
    }
    if !visible {
        if was_visible {
            let _ = w.hide();
        }
        return Ok(());
    }
    let width = 380.0;
    let (right, top, bottom) = banner_work_area(&app);
    // The floor is one row's worth: the "listening…" row is 40 pt and
    // was being shown in an 80 pt window with the text lost in the middle
    // (2026-09-27: "toast does not look good").
    let height = height.clamp(40.0, 700.0).min((bottom - top - 12.0).max(40.0));
    let target: Geometry = (width, height, right - width - 12.0, top);
    let current: Option<Geometry> = (|| {
        let scale = w.scale_factor().ok()?;
        let size = w.inner_size().ok()?.to_logical::<f64>(scale);
        let pos = w.outer_position().ok()?.to_logical::<f64>(scale);
        Some((size.width, size.height, pos.x, pos.y))
    })();
    let (resize, moved) = banner_moves(current, target);
    let r1 = if resize { w.set_size(tauri::LogicalSize::new(target.0, target.1)) } else { Ok(()) };
    let r2 = if moved { w.set_position(tauri::LogicalPosition::new(target.2, target.3)) } else { Ok(()) };
    let mut r3 = Ok(());
    if !was_visible {
        r3 = w.show();
    }
    raise_above_dock(&w);
    if r1.is_err() || r2.is_err() || r3.is_err() {
        banner_log(&format!("place failed: size={r1:?} pos={r2:?} show={r3:?}"));
    }
    Ok(())
}

/// What this Mac can execute once a proposal is confirmed.
#[tauri::command]
pub(crate) fn host_skills() -> Vec<skills::SkillInfo> {
    skills::infos()
}

/// The fields the user must still supply for this proposal.
#[tauri::command]
pub(crate) fn needed(component: String, content: Value) -> Vec<skills::Needed> {
    skills::find(&component).map(|s| s.needed(&content)).unwrap_or_default()
}

#[derive(Serialize)]
pub(crate) struct Executed {
    pub(crate) confirm: Value,
    pub(crate) outcome: Option<skills::Outcome>,
    pub(crate) error: Option<String>,
}

/// The decision as `POST /confirm` takes it: the card's own id, and the
/// candidate and revision the card carried, so that the assistant refuses an
/// approval of a card that was revised or closed since it was shown.
pub(crate) fn confirm_body(proposal_id: &str, candidate_id: Option<&str>, revision: Option<u64>, approved: bool, edited: Option<&Value>) -> Value {
    let mut body = json!({"proposal_id": proposal_id, "approved": approved, "edited_content": edited});
    if let Some(candidate) = candidate_id {
        body["candidate_id"] = json!(candidate);
    }
    if let Some(revision) = revision {
        body["revision"] = json!(revision);
    }
    body
}

/// What the host skill did, as `POST /executed` takes it. The candidate and
/// revision are the ones the assistant's answer to the confirm named: an
/// edit sent with the approval is the next revision.
pub(crate) fn executed_body(proposal_id: &str, confirm: &Value, ok: bool, detail: &str) -> Value {
    json!({
        "proposal_id": proposal_id,
        "candidate_id": confirm.pointer("/outcome/candidate_id"),
        "revision": confirm.pointer("/outcome/revision"),
        "status": if ok { "done" } else { "failed" },
        "detail": detail,
    })
}

/// Tell the assistant what the host skill did. A report that does not get
/// through is said in the log; the assistant then keeps the outcome as
/// "unknown", which is what it is.
fn report_executed(body: &Value) {
    match http_short().post(format!("{ASSISTANT}/executed")).timeout(Duration::from_secs(10)).json(body).send() {
        Ok(r) if r.status().is_success() => {}
        Ok(r) => banner_log(&format!("execute: the assistant did not take the outcome report ({})", r.status())),
        Err(e) => banner_log(&format!("execute: the outcome report did not reach the assistant: {e}")),
    }
}

/// Confirm-first, then do it here: the assistant records the decision
/// (and the proposal leaves its queue), then the host skill runs with the
/// proposal's content plus the user's overrides, and what it did is
/// reported back. `approved=false` records a rejection and runs nothing.
#[tauri::command]
pub(crate) async fn execute(proposal_id: String, candidate_id: Option<String>, revision: Option<u64>, component: String, content: Value, overrides: Value, approved: bool) -> Result<Executed, String> {
    touch_banner();
    tauri::async_runtime::spawn_blocking(move || {
        let mut merged = content.clone();
        if let (Some(m), Some(o)) = (merged.as_object_mut(), overrides.as_object()) {
            for (k, v) in o { m.insert(k.clone(), v.clone()); }
        }
        let skill = skills::find(&component);
        // This Mac has the last word, and it speaks first: a draft Calendar
        // or Mail would refuse must not be recorded as approved and only
        // then fail (2026-09-23). Rejecting one leaves the proposal live,
        // so the user fixes the field and confirms again.
        if approved {
            if let Some(s) = &skill {
                if let Err(e) = s.check(&merged) {
                    return Ok(Executed { confirm: Value::Null, outcome: None, error: Some(e) });
                }
            }
        }
        let body = confirm_body(&proposal_id, candidate_id.as_deref(), revision, approved, if approved { Some(&merged) } else { None });
        let confirm: Value = http_long().post(format!("{ASSISTANT}/confirm")).timeout(Duration::from_secs(30)).json(&body).send()
            .map_err(|e| format!("the assistant did not answer on {ASSISTANT}: {e}"))?
            .json().map_err(|e| e.to_string())?;
        if !approved {
            return Ok(Executed { confirm, outcome: None, error: None });
        }
        let accepted = confirm.pointer("/outcome/outcome").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if accepted != "approved" && accepted != "edited" {
            // Carry the assistant's own reason. Without it an expired
            // proposal and one the gate never saw both read "recorded
            // 'rejected'", which says nothing about why no mail opened
            // (2026-09-23). ConfirmGate fills `detail` for exactly these.
            let detail = confirm.pointer("/outcome/detail").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
            let why = if detail.is_empty() { format!("the assistant recorded '{accepted}', nothing executed") } else { format!("nothing executed: {detail}") };
            return Ok(Executed { confirm, outcome: None, error: Some(why) });
        }
        let skill = match skill {
            Some(s) => s,
            None => {
                let why = format!("no host skill for {component}");
                report_executed(&executed_body(&proposal_id, &confirm, false, &why));
                return Ok(Executed { confirm, outcome: None, error: Some(why) });
            }
        };
        // Calendar or Mail takes the front while this runs; the reopen that
        // can follow is still the banner's (see BANNER_TOUCHED).
        let done = skill.execute(&merged);
        touch_banner();
        let detail = match &done { Ok(outcome) => outcome.summary.as_str(), Err(e) => e.as_str() };
        report_executed(&executed_body(&proposal_id, &confirm, done.is_ok(), detail));
        match done {
            Ok(outcome) => Ok(Executed { confirm, outcome: Some(outcome), error: None }),
            Err(e) => Ok(Executed { confirm, outcome: None, error: Some(e) }),
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The three ratings of a card (study mode, 2026-10-11): needed, correct,
/// could you have done it without. Logged by the assistant (`POST /rate`);
/// the card asks for them before Close or Confirm.
#[tauri::command]
pub(crate) async fn rate(card_id: String, needed: bool, correct: bool, without: bool) -> Result<Value, String> {
    touch_banner();
    tauri::async_runtime::spawn_blocking(move || {
        http_short().post(format!("{ASSISTANT}/rate")).timeout(Duration::from_secs(10))
            .json(&json!({"card_id": card_id, "needed": needed, "correct": correct, "could_without": without})).send()
            .map_err(|e| e.to_string())?
            .json::<Value>().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// The TikTok gesture: this card goes and so does the rest of the press.
#[tauri::command]
pub(crate) async fn skip(surface_id: String) -> Result<Value, String> {
    touch_banner();
    tauri::async_runtime::spawn_blocking(move || {
        http_long().post(format!("{ASSISTANT}/dismiss")).timeout(Duration::from_secs(30)).json(&json!({"surface_id": surface_id, "reason": "skip"})).send()
            .map_err(|e| e.to_string())?
            .json::<Value>().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banner_place_is_a_no_op_within_a_pixel() {
        let target = (380.0, 212.0, 1048.0, 48.0);
        // no window geometry known: do both
        assert_eq!(banner_moves(None, target), (true, true));
        // the same, or under a pixel off: nothing
        assert_eq!(banner_moves(Some(target), target), (false, false));
        assert_eq!(banner_moves(Some((380.4, 211.6, 1048.2, 47.9)), target), (false, false));
        // the content grew: resize only
        assert_eq!(banner_moves(Some((380.0, 180.0, 1048.0, 48.0)), target), (true, false));
        // another screen: move only
        assert_eq!(banner_moves(Some((380.0, 212.0, 2000.0, 48.0)), target), (false, true));
    }

    #[test]
    fn a_right_dock_is_reserved_when_visibleframe_ignores_it() {
        // The development Mac: Dock on the right, tiles of 47, not hidden.
        let (right, bottom) = dock_reserve("right", 47.0, false);
        assert!((right - 67.0).abs() < 1e-9 && bottom == 0.0);
        // the banner's right edge lands left of the strip
        let screen_w = 1512.0;
        let x = (screen_w - right) - 380.0 - 12.0;
        assert!(x + 380.0 <= screen_w - 67.0);
    }

    #[test]
    fn a_page_that_still_polls_is_never_reloaded() {
        let now = Instant::now();
        assert!(page_alive(Some(now - Duration::from_millis(1200)), now), "a page hiding a card on purpose");
        assert!(!page_alive(Some(now - Duration::from_secs(8)), now), "a page that stopped");
        assert!(!page_alive(None, now), "a page that never ran");
    }

    #[test]
    fn a_reopen_right_after_a_banner_click_is_the_banners() {
        let now = Instant::now();
        assert!(banner_recent(Some(now - Duration::from_millis(900)), now));
        assert!(!banner_recent(Some(now - Duration::from_secs(10)), now), "a Dock click later is the person's");
        assert!(!banner_recent(None, now));
    }

    #[test]
    fn the_area_is_the_menu_bar_display_less_its_dock() {
        // the built-in display (primary, the menu bar), Dock on the right
        let (right, top, bottom) = area_within((0.0, 0.0, 1512.0, 982.0), (0.0, 33.0, 1512.0, 949.0), dock_reserve("right", 47.0, false));
        assert_eq!((right, top, bottom), (1512.0 - 67.0, 45.0, 982.0));
        // the old bug's numbers: the external display to the left (x=-1680) gave right=-67
        let (right, _, _) = area_within((-1680.0, -68.0, 1680.0, 1050.0), (-1680.0, -68.0, 1680.0, 1050.0), dock_reserve("right", 47.0, false));
        assert_eq!(right, -67.0, "why the banner must not be placed on the external display");
    }

    #[test]
    fn a_hidden_or_left_dock_reserves_nothing_on_the_right() {
        assert_eq!(dock_reserve("right", 47.0, true), (0.0, 0.0));
        assert_eq!(dock_reserve("left", 64.0, false), (0.0, 0.0));
        assert_eq!(dock_reserve("", 48.0, false), (0.0, 0.0));
    }

    #[test]
    fn a_bottom_dock_caps_the_height() {
        let (right, bottom) = dock_reserve("bottom", 48.0, false);
        assert_eq!(right, 0.0);
        assert!((bottom - 68.0).abs() < 1e-9);
        // a 700 pt card on a 720 pt screen with a bottom Dock is cut to fit
        let (top, area_bottom) = (36.0, 720.0 - bottom);
        let height = 700.0f64.clamp(80.0, 700.0).min((area_bottom - top - 12.0).max(80.0));
        assert!(height < 700.0 && top + height + 12.0 <= area_bottom);
    }

    #[test]
    fn a_confirm_names_the_candidate_and_revision_when_the_card_had_them() {
        let edited = json!({"subject": "Deploy"});
        let body = confirm_body("p1", Some("c1"), Some(2), true, Some(&edited));
        assert_eq!(body, json!({"proposal_id": "p1", "candidate_id": "c1", "revision": 2, "approved": true, "edited_content": {"subject": "Deploy"}}));
        // a card from an older assistant, and a rejection: the body as it always was
        assert_eq!(confirm_body("p1", None, None, false, None), json!({"proposal_id": "p1", "approved": false, "edited_content": null}));
    }

    #[test]
    fn the_outcome_report_names_the_revision_the_assistant_decided() {
        let confirm = json!({"outcome": {"outcome": "edited", "candidate_id": "c1", "revision": 3}});
        assert_eq!(executed_body("p1", &confirm, true, "draft opened in Mail"),
                   json!({"proposal_id": "p1", "candidate_id": "c1", "revision": 3, "status": "done", "detail": "draft opened in Mail"}));
        // an older assistant's answer has neither: the card's id alone names it
        assert_eq!(executed_body("p1", &json!({"outcome": {"outcome": "approved"}}), false, "Mail refused"),
                   json!({"proposal_id": "p1", "candidate_id": null, "revision": null, "status": "failed", "detail": "Mail refused"}));
    }

    #[test]
    fn the_watchdog_reads_liveness_off_a_queue_snapshot() {
        assert!(!queue_has_live(&json!({"recall": {"live": null}, "action": {"live": null}})));
        assert!(queue_has_live(&json!({"recall": {"live": {"id": 1}}, "action": {}})));
        assert!(!queue_has_live(&Value::Null));
    }
}
