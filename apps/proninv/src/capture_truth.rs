//! Whether each capture signal is really recording (2026-09-28).
//!
//! At 20:01 the menu said "Capturing … microphone" while the microphone had
//! not recorded a sample: "Running" was one HTTP 2xx from screenpipe's
//! `/health`, and the words after it were the settings switches. The first
//! eleven seconds of a request were lost behind that line. So nothing on
//! screen reads a switch any more; it reads this, and this reads what is
//! flowing:
//!
//! - Screen: screenpipe's vision holds a monitor, and it has written a frame
//!   since it started, within `SCREEN_FRESH_MS` (idle capture is every 30 s;
//!   an identical frame deduplicated still counts, the capture ran).
//! - Microphone: an input device delivered a buffer *with sound* within
//!   `AUDIO_FRESH_MS`. A working microphone is never silent to the last bit;
//!   a zero-filled stream is a hijacked one.
//! - System audio: an output device delivered a buffer, silent or not,
//!   within `AUDIO_FRESH_MS` -- nothing playing is still recording.
//! - Memory: window-buffer's poll and ingest-forwarder's push both finished
//!   a whole cycle within `MEMORY_FRESH_MS` (their heartbeat files).
//!
//! The facts come from screenpipe's `GET /capture/status` (thesis route) and
//! the heartbeats; every threshold is here, so the judgement lives in one
//! place. `Starting` and `NotRecording` differ only in the log: on screen,
//! anything but `Recording` is simply not shown as recording.

use serde::Serialize;
use serde_json::Value;

use crate::settings::Settings;

pub const AUDIO_FRESH_MS: u64 = 3_000;
pub const SCREEN_FRESH_MS: u64 = 65_000;
pub const MEMORY_FRESH_MS: u64 = 10_000;
/// How long a signal may take to start before it counts as not recording.
pub const STARTUP_GRACE_MS: u64 = 15_000;
/// A `/capture/status` older than this is no evidence of anything.
pub const STATUS_STALE_MS: u64 = 6_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SignalState {
    #[default]
    Off,
    Starting,
    Recording,
    NotRecording,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Default)]
pub struct Signal {
    pub state: SignalState,
    /// Why it is not recording (for the log), `None` otherwise.
    pub why: Option<String>,
}

impl Signal {
    fn off() -> Self {
        Signal::default()
    }
    fn recording() -> Self {
        Signal { state: SignalState::Recording, why: None }
    }
    fn not(state: SignalState, why: impl Into<String>) -> Self {
        Signal { state, why: Some(why.into()) }
    }
    pub fn is_recording(&self) -> bool {
        self.state == SignalState::Recording
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Default)]
pub struct Signals {
    pub screen: Signal,
    pub microphone: Signal,
    pub system_audio: Signal,
    pub memory: Signal,
}

impl Signals {
    /// The capture signals recording right now, as the menu names them.
    pub fn recording_names(&self) -> Vec<&'static str> {
        let mut out = vec![];
        if self.screen.is_recording() {
            out.push("screen");
        }
        if self.microphone.is_recording() {
            out.push("microphone");
        }
        if self.system_audio.is_recording() {
            out.push("system audio");
        }
        out
    }

    /// One line per signal that is on but not recording, for the app log
    /// when it changes.
    pub fn describe(&self) -> String {
        let one = |name: &str, s: &Signal| match s.state {
            SignalState::Off => None,
            SignalState::Recording => Some(format!("{name} recording")),
            SignalState::Starting => Some(format!("{name} starting ({})", s.why.as_deref().unwrap_or(""))),
            SignalState::NotRecording => Some(format!("{name} NOT recording ({})", s.why.as_deref().unwrap_or(""))),
        };
        [one("screen", &self.screen), one("microphone", &self.microphone), one("system audio", &self.system_audio), one("memory", &self.memory)]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// What the judgement reads.
pub struct Inputs<'a> {
    pub settings: &'a Settings,
    /// screenpipe's supervisor phase is Running.
    pub screenpipe_up: bool,
    /// `GET /capture/status`, and how old that answer is.
    pub status: Option<(&'a Value, u64)>,
    /// (window-buffer, ingest-forwarder) `last_ok_ms`, if their heartbeat
    /// files say they ever finished a cycle.
    pub memory_ok_ms: (Option<u64>, Option<u64>),
    /// When the capture services were (re)started, epoch ms (for the grace).
    pub capture_since_ms: Option<u64>,
    /// Wall clock, epoch ms.
    pub now_ms: u64,
}

fn u(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0)
}

pub fn judge(i: &Inputs) -> Signals {
    let c = &i.settings.capture;
    if !i.settings.capture_on() {
        return Signals::default();
    }
    // Not up yet, or no fresh answer: every switched-on signal is waiting.
    let status = i.status.filter(|(_, age)| *age <= STATUS_STALE_MS).map(|(v, _)| v);
    let started = i.capture_since_ms.map(|t| i.now_ms.saturating_sub(t)).unwrap_or(0);
    let waiting = |why: &str| {
        if started <= STARTUP_GRACE_MS {
            Signal::not(SignalState::Starting, why)
        } else {
            Signal::not(SignalState::NotRecording, why)
        }
    };
    let (screen, microphone, system_audio) = match (i.screenpipe_up, status) {
        (true, Some(st)) => {
            let now = u(st, "now");
            let since_start = now.saturating_sub(u(st, "started_at"));
            // The grace runs from whichever started later: the switch-driven
            // restart (capture_since) or screenpipe itself.
            let in_grace = started <= STARTUP_GRACE_MS || since_start <= STARTUP_GRACE_MS;
            let late = |why: String| Signal::not(if in_grace { SignalState::Starting } else { SignalState::NotRecording }, why);
            (
                if c.screen { screen_signal(st, now, &late) } else { Signal::off() },
                if c.audio_mic { audio_signal(st, now, "input", &late) } else { Signal::off() },
                if c.audio_system { audio_signal(st, now, "output", &late) } else { Signal::off() },
            )
        }
        (up, _) => {
            let why = if up { "no capture status from screenpipe" } else { "screenpipe is not running" };
            (
                if c.screen { waiting(why) } else { Signal::off() },
                if c.audio_mic { waiting(why) } else { Signal::off() },
                if c.audio_system { waiting(why) } else { Signal::off() },
            )
        }
    };
    let fresh = |t: Option<u64>| t.map(|t| i.now_ms.saturating_sub(t) <= MEMORY_FRESH_MS).unwrap_or(false);
    let memory = match (fresh(i.memory_ok_ms.0), fresh(i.memory_ok_ms.1)) {
        (true, true) => Signal::recording(),
        (false, _) => waiting("window-buffer has not finished a poll lately"),
        (_, false) => waiting("ingest-forwarder has not pushed everything lately"),
    };
    Signals { screen, microphone, system_audio, memory }
}

fn screen_signal(st: &Value, now: u64, late: &dyn Fn(String) -> Signal) -> Signal {
    let Some(sc) = st.get("screen") else { return late("screenpipe reported no screen".into()) };
    if sc.get("enabled").and_then(Value::as_bool) == Some(false) {
        return late("screenpipe runs with vision disabled".into());
    }
    if sc.get("paused").and_then(Value::as_bool).unwrap_or(true) {
        return late("screen not switched on in screenpipe yet".into());
    }
    let since = u(sc, "running_since");
    if since == 0 || u(sc, "monitors") == 0 {
        return late("no monitor is being captured".into());
    }
    if sc.get("locked").and_then(Value::as_bool).unwrap_or(false) {
        return Signal::not(SignalState::NotRecording, "the screen is locked");
    }
    let last = u(sc, "last_frame_at");
    // Frame times are whole seconds: a first frame half a second after the
    // start can read as a second before it.
    if last + 1_000 < since {
        return late("no frame since vision started".into());
    }
    if now.saturating_sub(last) > SCREEN_FRESH_MS {
        return Signal::not(SignalState::NotRecording, format!("no frame for {} s", now.saturating_sub(last) / 1000));
    }
    Signal::recording()
}

fn audio_signal(st: &Value, now: u64, kind: &str, late: &dyn Fn(String) -> Signal) -> Signal {
    let devices: Vec<&Value> = st
        .get("audio")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter(|d| d.get("kind").and_then(Value::as_str) == Some(kind)).collect())
        .unwrap_or_default();
    let live: Vec<&&Value> = devices.iter().filter(|d| !d.get("user_disabled").and_then(Value::as_bool).unwrap_or(false)).collect();
    let what = if kind == "input" { "microphone" } else { "system audio" };
    if live.is_empty() {
        return late(format!("no {what} device is open"));
    }
    // The microphone counts only a buffer with sound; system audio any buffer.
    let clock = if kind == "input" { "last_sound_at" } else { "last_buffer_at" };
    let newest = live.iter().map(|d| u(d, clock)).max().unwrap_or(0);
    if newest == 0 {
        return late(format!("{what} has delivered nothing yet"));
    }
    let age = now.saturating_sub(newest);
    if age > AUDIO_FRESH_MS {
        let name = live.iter().max_by_key(|d| u(d, clock)).and_then(|d| d.get("name")).and_then(Value::as_str).unwrap_or(what);
        return Signal::not(SignalState::NotRecording, format!("nothing from {name} for {:.0} s", age as f64 / 1000.0));
    }
    Signal::recording()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // 20:01:10 local, as epoch ms (the 2026-09-28 press).
    const T: u64 = 1_790_614_870_000;

    fn settings(screen: bool, mic: bool, sys: bool) -> Settings {
        let mut s = Settings::default();
        s.capture.screen = screen;
        s.capture.audio_mic = mic;
        s.capture.audio_system = sys;
        s
    }

    fn status(now: u64, started: u64, screen: Value, audio: Value) -> Value {
        json!({"now": now, "started_at": started, "screen": screen, "audio": audio})
    }

    fn inputs<'a>(s: &'a Settings, st: Option<&'a Value>, now: u64) -> Inputs<'a> {
        Inputs {
            settings: s,
            screenpipe_up: true,
            status: st.map(|v| (v, 1_000)),
            memory_ok_ms: (Some(now - 1_000), Some(now - 2_000)),
            capture_since_ms: Some(T - 12_000),
            now_ms: now,
        }
    }

    fn mic(first_sound: u64, last_sound: u64) -> Value {
        json!({"name": "MacBook Pro Microphone (input)", "kind": "input", "user_disabled": false,
               "first_buffer_at": first_sound, "last_buffer_at": last_sound, "first_sound_at": first_sound, "last_sound_at": last_sound})
    }

    #[test]
    fn switches_off_is_off_everywhere() {
        let s = settings(false, false, false);
        assert_eq!(judge(&inputs(&s, None, T)), Signals::default());
    }

    #[test]
    fn the_2001_timeline_mic_is_starting_until_its_first_sound() {
        // screenpipe answered /health at 20:00:59; the mic only opened at 20:01:10.
        let s = settings(false, true, false);
        let before = status(T - 5_000, T - 11_000, json!({"enabled": true, "paused": true, "monitors": 0, "running_since": 0, "last_frame_at": 0, "locked": false}), json!([]));
        let got = judge(&inputs(&s, Some(&before), T - 5_000));
        assert_eq!(got.microphone.state, SignalState::Starting);
        assert!(got.recording_names().is_empty(), "nothing is shown as recording");
        let after = status(T + 500, T - 11_000, json!({"enabled": true, "paused": true}), json!([mic(T + 100, T + 400)]));
        let got = judge(&inputs(&s, Some(&after), T + 500));
        assert_eq!(got.microphone.state, SignalState::Recording);
        assert_eq!(got.recording_names(), vec!["microphone"]);
    }

    #[test]
    fn a_mic_that_went_quiet_to_the_bit_is_not_recording() {
        let s = settings(false, true, false);
        let st = status(T + 60_000, T - 60_000, json!({}), json!([mic(T, T + 50_000)]));
        let got = judge(&inputs(&s, Some(&st), T + 60_000));
        assert_eq!(got.microphone.state, SignalState::NotRecording);
        assert!(got.microphone.why.as_deref().unwrap().contains("MacBook Pro Microphone"));
    }

    #[test]
    fn a_mic_that_never_opened_past_the_grace_is_not_recording() {
        let s = settings(false, true, false);
        let st = status(T + 60_000, T - 60_000, json!({}), json!([]));
        let mut i = inputs(&s, Some(&st), T + 60_000);
        i.capture_since_ms = Some(T - 60_000);
        assert_eq!(judge(&i).microphone.state, SignalState::NotRecording);
    }

    #[test]
    fn system_audio_playing_nothing_is_still_recording() {
        let s = settings(false, false, true);
        let out = json!({"name": "System Audio (output)", "kind": "output", "user_disabled": false,
                         "first_buffer_at": T, "last_buffer_at": T + 29_500, "first_sound_at": 0, "last_sound_at": 0});
        let st = status(T + 30_000, T - 60_000, json!({}), json!([out]));
        assert_eq!(judge(&inputs(&s, Some(&st), T + 30_000)).system_audio.state, SignalState::Recording);
    }

    #[test]
    fn a_user_disabled_device_does_not_count() {
        let s = settings(false, true, false);
        let mut m = mic(T, T + 900);
        m["user_disabled"] = json!(true);
        let st = status(T + 1_000, T - 60_000, json!({}), json!([m]));
        let mut i = inputs(&s, Some(&st), T + 1_000);
        i.capture_since_ms = Some(T - 60_000);
        assert_eq!(judge(&i).microphone.state, SignalState::NotRecording);
    }

    #[test]
    fn screen_needs_a_frame_since_it_started() {
        let s = settings(true, false, false);
        let sc = |last: u64| json!({"enabled": true, "paused": false, "monitors": 2, "running_since": T, "last_frame_at": last, "locked": false});
        let st = status(T + 2_000, T - 60_000, sc(T - 30_000), json!([]));
        let mut i = inputs(&s, Some(&st), T + 2_000);
        i.capture_since_ms = Some(T - 60_000);
        assert_eq!(judge(&i).screen.state, SignalState::NotRecording, "a frame from before the start is not this session's");
        // written in the same second as the start (whole-second stamps)
        let st = status(T + 2_000, T - 60_000, sc(T - 400), json!([]));
        assert_eq!(judge(&inputs(&s, Some(&st), T + 2_000)).screen.state, SignalState::Recording);
        let st = status(T + 70_000, T - 60_000, sc(T), json!([]));
        assert_eq!(judge(&inputs(&s, Some(&st), T + 70_000)).screen.state, SignalState::NotRecording);
    }

    #[test]
    fn a_paused_or_locked_screen_is_not_recording() {
        let s = settings(true, false, false);
        let st = status(T, T - 60_000, json!({"enabled": true, "paused": true, "monitors": 0, "running_since": 0, "last_frame_at": 0}), json!([]));
        assert!(!judge(&inputs(&s, Some(&st), T)).screen.is_recording());
        let st = status(T, T - 60_000, json!({"enabled": true, "paused": false, "monitors": 1, "running_since": T - 5_000, "last_frame_at": T - 1_000, "locked": true}), json!([]));
        assert_eq!(judge(&inputs(&s, Some(&st), T)).screen.state, SignalState::NotRecording);
    }

    #[test]
    fn a_stale_or_missing_status_is_no_evidence() {
        let s = settings(true, true, false);
        let st = status(T, T - 60_000, json!({}), json!([mic(T - 100, T - 100)]));
        let mut i = inputs(&s, Some(&st), T);
        i.status = Some((&st, STATUS_STALE_MS + 1));
        let got = judge(&i);
        assert!(!got.microphone.is_recording() && !got.screen.is_recording());
        i.screenpipe_up = false;
        i.status = None;
        assert_eq!(judge(&i).microphone.state, SignalState::Starting);
    }

    #[test]
    fn memory_needs_both_daemons_fresh() {
        let s = settings(false, true, false);
        let mut i = inputs(&s, None, T);
        assert!(judge(&i).memory.is_recording());
        i.memory_ok_ms = (Some(T - 1_000), Some(T - MEMORY_FRESH_MS - 1));
        i.capture_since_ms = Some(T - 60_000);
        let m = judge(&i).memory;
        assert_eq!(m.state, SignalState::NotRecording);
        assert!(m.why.unwrap().contains("ingest-forwarder"));
        i.memory_ok_ms = (None, Some(T));
        assert!(judge(&i).memory.why.unwrap().contains("window-buffer"));
    }
}
