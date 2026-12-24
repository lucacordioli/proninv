//! The menu bar item: proninv is an accessory app (no Dock icon, `LSUIElement`)
//! that lives here. The icon is drawn in code as a template image (macOS
//! tints it): a ring when idle, a disc while capturing. The menu carries the
//! four switches, the press, and the way to the window.

use tauri::image::Image;
use tauri::menu::{CheckMenuItem, Menu, MenuBuilder, MenuItem, PredefinedMenuItem};
use tauri::tray::{TrayIcon, TrayIconBuilder};
use tauri::AppHandle;

use crate::capture_truth::Signals;
use crate::settings::Settings;
use crate::supervisor::{Phase, ProcessState};

pub const TRAY_ID: &str = "proninv";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Look {
    Idle,
    Capturing,
    Degraded,
}

/// An 18×18 template icon at 2× (36×36): a ring, or a disc, or a ring with a dot.
fn icon(look: Look) -> Image<'static> {
    let n = 36usize;
    let (cx, cy, r) = (17.5f32, 17.5f32, 13.0f32);
    let mut rgba = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
            let a = match look {
                Look::Capturing => (r - d + 0.5).clamp(0.0, 1.0),
                Look::Idle => ((r - d + 0.5).clamp(0.0, 1.0) - (r - 3.6 - d + 0.5).clamp(0.0, 1.0)).clamp(0.0, 1.0),
                Look::Degraded => {
                    let ring = ((r - d + 0.5).clamp(0.0, 1.0) - (r - 3.6 - d + 0.5).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let dot = (4.5 - d + 0.5).clamp(0.0, 1.0);
                    ring.max(dot)
                }
            };
            let i = (y * n + x) * 4;
            rgba[i] = 0;
            rgba[i + 1] = 0;
            rgba[i + 2] = 0;
            rgba[i + 3] = (a * 255.0) as u8;
        }
    }
    Image::new_owned(rgba, n as u32, n as u32)
}

/// Frames of the bounce the icon does while a press is in flight: one hop
/// and a short rest per second, at `BOUNCE_FRAME_MS` (about 30 fps). Eight
/// frames at 120 ms moved the disc 1.5 px at a time, eight times a second,
/// and read as lag (2026-09-28).
pub const BOUNCE_FRAMES: u8 = 30;
pub const BOUNCE_FRAME_MS: u64 = 33;
/// The share of a cycle spent in the air; the rest is the disc at rest.
const HOP: f32 = 0.6;

/// How far above its resting place the disc sits in frame `i` of the
/// bounce, in pixels of the 36-px image: a half sine over the hop, then
/// still.
pub fn bounce_offset(i: u8) -> f32 {
    let t = (i % BOUNCE_FRAMES) as f32 / BOUNCE_FRAMES as f32;
    if t >= HOP {
        return 0.0;
    }
    5.0 * (std::f32::consts::PI * t / HOP).sin()
}

/// Every frame of the bounce, drawn once and kept: the thread only swaps
/// them in.
pub fn bounce_frames() -> &'static [Image<'static>] {
    static FRAMES: std::sync::OnceLock<Vec<Image<'static>>> = std::sync::OnceLock::new();
    FRAMES.get_or_init(|| (0..BOUNCE_FRAMES).map(pressing_frame).collect())
}

/// The disc, lifted by the bounce. Same template alpha as `icon`, so the
/// menu bar tints it the same way (2026-09-27: "a bouncing effect
/// like they are doing for the wifi").
pub fn pressing_frame(i: u8) -> Image<'static> {
    let n = 36usize;
    let (cx, cy, r) = (17.5f32, 17.5f32 - bounce_offset(i), 11.0f32);
    let mut rgba = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt();
            let a = (r - d + 0.5).clamp(0.0, 1.0);
            let k = (y * n + x) * 4;
            rgba[k + 3] = (a * 255.0) as u8;
        }
    }
    Image::new_owned(rgba, n as u32, n as u32)
}

/// Whether a press is in flight, read off the app state (absent in tests).
fn pressing(app: &AppHandle) -> bool {
    use tauri::Manager;
    app.try_state::<crate::state::AppState>().map(|s| s.pressing.load(std::sync::atomic::Ordering::SeqCst) > 0).unwrap_or(false)
}

/// What is really recording, read off the app state (empty in tests and
/// before the first refresh -- nothing is shown as recording until it is).
fn signals(app: &AppHandle) -> Signals {
    use tauri::Manager;
    app.try_state::<crate::state::AppState>().map(|s| s.cache.lock().unwrap().signals.clone()).unwrap_or_default()
}

/// The capturing disc only while something really records (2026-09-28:
/// it used to follow screenpipe's HTTP health, eleven seconds before the
/// microphone took a sample).
pub fn look_for(procs: &[ProcessState], signals: &Signals) -> Look {
    if procs.iter().any(|p| matches!(p.phase, Phase::Failed | Phase::Degraded)) {
        return Look::Degraded;
    }
    if !signals.recording_names().is_empty() {
        return Look::Capturing;
    }
    Look::Idle
}

fn status_line(settings: &Settings, procs: &[ProcessState], signals: &Signals) -> String {
    if let Some(p) = procs.iter().find(|p| p.phase == Phase::Failed) {
        return format!("{} failed", p.id);
    }
    if let Some(p) = procs.iter().find(|p| p.phase == Phase::Degraded) {
        return format!("{}: {}", p.id, p.hint.as_deref().unwrap_or("degraded").lines().next().unwrap_or(""));
    }
    // Only what is really recording is named; a switched-on signal that is
    // not recording is simply not in the line (2026-09-28: "if you are
    // recording then show, if you are not do not").
    let recording = signals.recording_names();
    if settings.capture_on() && !recording.is_empty() {
        return format!("Capturing {}", recording.join(", "));
    }
    if procs.iter().any(|p| p.id == "assistant" && p.phase == Phase::Running) { "Ready to press".into() } else { "Starting…".into() }
}

pub fn menu(app: &AppHandle, settings: &Settings, procs: &[ProcessState]) -> tauri::Result<Menu<tauri::Wry>> {
    let in_flight = pressing(app);
    let status = MenuItem::with_id(app, "status", if in_flight { "Pressing…".to_string() } else { status_line(settings, procs, &signals(app)) }, false, None::<&str>)?;
    let screen = CheckMenuItem::with_id(app, "capture:screen", "Screen", true, settings.capture.screen, None::<&str>)?;
    let mic = CheckMenuItem::with_id(app, "capture:audio_mic", "Microphone", true, settings.capture.audio_mic, None::<&str>)?;
    let sys = CheckMenuItem::with_id(app, "capture:audio_system", "System audio", true, settings.capture.audio_system, None::<&str>)?;
    let write = CheckMenuItem::with_id(app, "writing", "Write memory", true, settings.memory.writing, None::<&str>)?;
    // A live press listens for what is said after it, so with both audio
    // switches off there is nothing for it to hear. Say so HERE -- greyed
    // out, in the menu the user opens to press -- rather than answering a
    // press with a banner telling them about a switch they set themselves
    // (2026-09-23: such a banner is the opposite of not being invasive).
    // And greyed while a press is in flight: a second press would only
    // queue behind the first (2026-09-27).
    let can_hear = settings.press_can_hear() && !in_flight;
    let press_label = if in_flight {
        "Pressing…".to_string()
    } else if can_hear {
        "Press now".to_string()
    } else {
        "Press now — needs Microphone or System audio".to_string()
    };
    let press = MenuItem::with_id(app, "press", press_label, can_hear, Some("Ctrl+Alt+Space"))?;
    let next = MenuItem::with_id(app, "next", "Regenerate", can_hear, None::<&str>)?;
    let skip = MenuItem::with_id(app, "skip", "Skip", true, None::<&str>)?;
    let open = MenuItem::with_id(app, "open", "Open proninv…", true, None::<&str>)?;
    // A kiosk session (the study runner) keeps the participant out of Settings.
    let prefs = MenuItem::with_id(app, "settings", "Settings…", !(settings.study.enabled && settings.study.kiosk), None::<&str>)?;
    let logs = MenuItem::with_id(app, "logs", "Show logs", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit proninv", true, Some("Cmd+Q"))?;
    MenuBuilder::new(app)
        .item(&status)
        .item(&PredefinedMenuItem::separator(app)?)
        .items(&[&screen, &mic, &sys, &write])
        .item(&PredefinedMenuItem::separator(app)?)
        .items(&[&press, &next, &skip])
        .item(&PredefinedMenuItem::separator(app)?)
        .items(&[&open, &prefs, &logs])
        .item(&PredefinedMenuItem::separator(app)?)
        .item(&quit)
        .build()
}

pub fn build(app: &AppHandle, settings: &Settings, procs: &[ProcessState], on_menu: impl Fn(&AppHandle, &str) + Send + Sync + 'static) -> tauri::Result<TrayIcon> {
    TrayIconBuilder::with_id(TRAY_ID)
        .icon(icon(look_for(procs, &signals(app))))
        .icon_as_template(true)
        .tooltip("proninv")
        .menu(&menu(app, settings, procs)?)
        .show_menu_on_left_click(true)
        .on_menu_event(move |app, event| on_menu(app, event.id().as_ref()))
        .build(app)
}

/// Repaint the icon and rebuild the menu after a change.
pub fn refresh(app: &AppHandle, settings: &Settings, procs: &[ProcessState]) {
    let Some(tray) = app.tray_by_id(TRAY_ID) else { return };
    // While a press is in flight the bounce thread owns the icon (press.rs);
    // repainting here would stamp a still frame over it for 120 ms.
    if !pressing(app) {
        let _ = tray.set_icon_with_as_template(Some(icon(look_for(procs, &signals(app)))), true);
    }
    if let Ok(m) = menu(app, settings, procs) {
        let _ = tray.set_menu(Some(m));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proc(id: &str, phase: Phase) -> ProcessState {
        ProcessState { id: id.into(), phase, pid: None, adopted: false, restarts: 0, hint: None, since_seconds: 0 }
    }

    #[test]
    fn look_and_status_name_only_what_really_records() {
        use crate::capture_truth::{Signal, SignalState};
        let rec = Signal { state: SignalState::Recording, why: None };
        let starting = Signal { state: SignalState::Starting, why: Some("no buffer yet".into()) };
        let mut s = Settings::default();
        let idle = vec![proc("memory-api", Phase::Running), proc("assistant", Phase::Running)];
        let none = Signals::default();
        assert_eq!(look_for(&idle, &none), Look::Idle);
        assert_eq!(status_line(&s, &idle, &none), "Ready to press");
        s.capture.screen = true;
        s.capture.audio_mic = true;
        let mut on = idle.clone();
        on.push(proc("screenpipe", Phase::Running));
        // 20:00:59: screenpipe answers, nothing records yet -- nothing is claimed.
        let waiting = Signals { screen: starting.clone(), microphone: starting.clone(), ..Default::default() };
        assert_eq!(look_for(&on, &waiting), Look::Idle);
        assert_eq!(status_line(&s, &on, &waiting), "Ready to press");
        // the screen records, the microphone does not yet: only the screen is named
        let half = Signals { screen: rec.clone(), microphone: starting, ..Default::default() };
        assert_eq!(look_for(&on, &half), Look::Capturing);
        assert_eq!(status_line(&s, &on, &half), "Capturing screen");
        let both = Signals { screen: rec.clone(), microphone: rec, ..Default::default() };
        assert_eq!(status_line(&s, &on, &both), "Capturing screen, microphone");
        on[2].phase = Phase::Degraded;
        on[2].hint = Some("screen recording permission lost\nmore".into());
        assert_eq!(look_for(&on, &both), Look::Degraded);
        assert_eq!(status_line(&s, &on, &both), "screenpipe: screen recording permission lost");
    }

    #[test]
    fn the_bounce_lifts_the_disc_and_sets_it_down() {
        // rest at the ends, highest in the middle
        assert_eq!(bounce_offset(0), 0.0);
        let peak_i = (BOUNCE_FRAMES as f32 * HOP / 2.0) as u8;
        assert!(bounce_offset(peak_i) > bounce_offset(peak_i / 2) && bounce_offset(peak_i / 2) > 0.0);
        assert_eq!(bounce_offset(BOUNCE_FRAMES - 1), 0.0, "the end of a cycle is the rest");
        assert!(bounce_offset(BOUNCE_FRAMES) < 0.01, "the last frame wraps to frame 0");
        // no step bigger than a pixel: that is what read as lag
        for i in 0..BOUNCE_FRAMES {
            assert!((bounce_offset(i + 1) - bounce_offset(i)).abs() <= 1.1, "frame {i}");
        }
        assert_eq!(bounce_frames().len(), BOUNCE_FRAMES as usize);
        let top_row = |img: &Image<'_>| img.rgba().chunks(4).enumerate().find(|(_, p)| p[3] > 0).map(|(i, _)| i / 36).unwrap();
        let rest = pressing_frame(0);
        let peak = pressing_frame(peak_i);
        assert!(top_row(&peak) < top_row(&rest), "the disc is higher at the peak");
        for i in 0..BOUNCE_FRAMES {
            let img = pressing_frame(i);
            assert_eq!((img.width(), img.height()), (36, 36));
            let alpha: u32 = img.rgba().chunks(4).map(|p| p[3] as u32).sum();
            assert!(alpha > 1000, "frame {i} has ink");
        }
    }

    #[test]
    fn icons_are_square_template_alphas() {
        for look in [Look::Idle, Look::Capturing, Look::Degraded] {
            let img = icon(look);
            assert_eq!((img.width(), img.height()), (36, 36));
            let alpha: u32 = img.rgba().chunks(4).map(|p| p[3] as u32).sum();
            assert!(alpha > 1000, "icon has ink");
        }
    }
}
