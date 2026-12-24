//! The user's settings (`settings.json`, schema v2) and cloud credentials
//! (`credentials.env`, mode 0600, never inside the bundle).
//!
//! Every switch on the Home view is one field here; the supervisor derives
//! the process set from a `Settings` value (`services::desired`), so a
//! switch flip is: save, then reconcile. Saves are atomic (write next to the
//! file, rename), so a crash mid-write never leaves half a settings file.
//!
//! v1 (a single flag) is read as the defaults; keys this build no longer
//! has (the AirPods section, removed 2026-10-05) are ignored.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 2;

/// Models the UI offers. Local ones are Ollama tags behind `ollama_chat/`,
/// the litellm route the services already use; Azure ones need credentials.
pub const LOCAL_MODELS: [&str; 3] = ["ollama_chat/gemma3:4b", "ollama_chat/llama3.2:3b", "ollama_chat/qwen3:8b"];
// GPT-5 mini first: the default since 2026-09-29. On tonight's two live runs it
// rebuilt every address whisper broke (6 of 6, nano 4 of 6) and filled every
// field, for ~$0.004 a press. It runs with low reasoning (`press_effort`).
pub const AZURE_MODELS: [&str; 3] = ["azure/gpt-5-mini", "azure/gpt-5-nano", "azure/gpt-4.1"];

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Settings {
    pub version: u32,
    pub capture: Capture,
    pub memory: Memory,
    pub writer: Writer,
    pub press: Press,
    pub ollama: Ollama,
    pub ui: Ui,
    pub hotkeys: Hotkeys,
    pub study: Study,
    pub proactive: Proactive,
}

/// Help offered unasked (2026-10-27): the proactive loop as an everyday
/// setting. Before, the study's "proactive" condition was the only way to
/// start it. Off by default; while study mode is on, the study decides.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(default)]
pub struct Proactive {
    pub enabled: bool,
    /// The person's name, so a task someone else took is not offered
    /// (the reader's `NAMED_PERSON` rule). Empty: no name rule.
    pub name: String,
}

/// Study mode (2026-10-05): the tools of the October user study, behind one
/// switch. Off -- the default, and what every settings file written before
/// this date reads back as -- changes nothing anywhere: no chat view, no
/// unprompted cards, no log, the same environment for every service.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Study {
    pub enabled: bool,
    /// An anonymous id ("p07"); written on every line of the interaction log.
    pub participant: String,
    /// Which of the three tools this session uses: "press" (the key, as
    /// always), "chat" (typed, no key, no banner) or "proactive" (cards
    /// offered without a key).
    pub condition: String,
    /// Phase 1 of the study (2026-10-11), the Wizard of Oz: no model answers;
    /// a second researcher pushes pre-written cards from a control page the
    /// assistant serves (`/wizard`). The assistant then listens on every
    /// interface, and every request from another machine needs the token.
    pub wizard: bool,
    /// Minted when the wizard is first switched on (status.rs `settings_set`).
    pub wizard_token: String,
    /// The name the participant goes by in the calls ("Leonardo"): the
    /// proactive reader offers nothing for a task someone else took or was
    /// given by name (2026-10-12). Empty = unknown.
    pub persona: String,
    /// The one deck of this block (a call id such as "week-14-rollout"): the
    /// wizard's rules serve its cards only. Empty = every deck in the folder.
    pub deck: String,
    /// A session run by the study runner: the window shows only what the
    /// participant may see (the Chat tab when the condition is chat) -- no
    /// Home, no Settings, no condition name anywhere (2026-10-12).
    pub kiosk: bool,
    /// What the participant calls this assistant ("Assistant 2"): the Chat
    /// tab's title in a kiosk session. The protocol never names the mode.
    pub label: String,
    /// Where the participant's voice comes from (2026-10-14): "remote" (over
    /// Zoom: system audio outside the call; the laptop microphone is the
    /// experimenter, ignored), "local" (the microphone, as always), "" = local.
    pub voice: String,
}

pub const STUDY_CONDITIONS: [&str; 3] = ["press", "chat", "proactive"];

impl Default for Study {
    fn default() -> Self {
        Self { enabled: false, participant: String::new(), condition: "press".into(), wizard: false, wizard_token: String::new(),
               persona: String::new(), deck: String::new(), kiosk: false, label: String::new(), voice: String::new() }
    }
}

/// The keys that press from anywhere. Additive (`serde(default)`), so a
/// settings file written before 2026-09-23 reads back as the combination
/// that used to be hard-coded.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Hotkeys {
    /// A Tauri accelerator ("Control+Alt+Space"). Empty turns it off.
    pub press: String,
}

pub const DEFAULT_PRESS_HOTKEY: &str = "Control+Alt+Space";

impl Default for Hotkeys {
    fn default() -> Self {
        Self { press: DEFAULT_PRESS_HOTKEY.into() }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Capture {
    pub screen: bool,
    pub audio_mic: bool,
    pub audio_system: bool,
    /// The microphone to record from, by its CoreAudio name; empty is the
    /// system default. Additive (`serde(default)`), so a settings file
    /// written before 2026-09-22 reads back as "the system default".
    pub mic_device: String,
    /// Apps whose windows are never captured, by name (case-insensitive
    /// "contains", screenpipe's `App::` pattern; a value with `::` in it is
    /// passed through as an `App::Title` pattern). Password managers by
    /// default (2026-09-26): a frame of the Passwords app is a page of
    /// secrets OCR'd into a database on disk, and no memory is worth that.
    /// Additive: a file written before this field reads back with the
    /// defaults; an explicit empty list is a real choice and stays empty.
    #[serde(default = "default_excluded_apps")]
    pub excluded_apps: Vec<String>,
}

/// Never captured unless the user removes them. Names, not bundle ids,
/// because that is what screenpipe sees; "contains" so "Passwords" also
/// covers a localised "Passwords.app" title, and "1Password" its "1Password
/// 8" window.
pub const DEFAULT_EXCLUDED_APPS: &[&str] = &[
    "Passwords", "Keychain Access", "1Password", "Bitwarden", "LastPass", "Dashlane",
    "KeePassXC", "Enpass", "Proton Pass", "NordPass", "Strongbox",
];

fn default_excluded_apps() -> Vec<String> {
    DEFAULT_EXCLUDED_APPS.iter().map(|s| s.to_string()).collect()
}

impl Default for Capture {
    fn default() -> Self {
        Self { screen: false, audio_mic: false, audio_system: false, mic_device: String::new(), excluded_apps: default_excluded_apps() }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Memory {
    /// Off: turns are still recorded for live presses, no episode is written to the wiki.
    pub writing: bool,
    pub retention_days: u32,
    /// How soon a closed episode reaches the wiki: "nightly" (the default, cheapest:
    /// one write at 03:00), "hourly" (when idle, at most hourly), "live" (as slides
    /// close, after two quiet minutes). memory-api's writer mode.
    pub freshness: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Writer {
    /// The wiki writer, a local model (`LOCAL_MODELS`).
    pub model: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Press {
    pub model: String,
    /// Tried when `model` fails; empty for none.
    pub fallback: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
#[serde(default)]
pub struct Ollama {
    /// An Ollama outside the bundle to use instead (empty: the bundled one, or one already serving on :11434).
    pub path: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct Ui {
    pub show_json: bool,
    /// "light" (the default), "dark", "system" (follows macOS) or "futuristic".
    pub theme: String,
}

impl Default for Ui {
    fn default() -> Self {
        Self { show_json: false, theme: "light".into() }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            version: VERSION,
            capture: Capture::default(),
            memory: Memory::default(),
            writer: Writer::default(),
            press: Press::default(),
            ollama: Ollama::default(),
            ui: Ui::default(),
            hotkeys: Hotkeys::default(),
            study: Study::default(),
            proactive: Proactive::default(),
        }
    }
}
impl Default for Memory {
    fn default() -> Self { Self { writing: true, retention_days: 30, freshness: "nightly".into() } }
}
impl Default for Writer {
    fn default() -> Self { Self { model: LOCAL_MODELS[0].into() } }
}
impl Default for Press {
    // The fallback is nano, not GPT-4.1: this Azure resource has no gpt-4.1
    // deployment (a call returns DeploymentNotFound, 2026-09-29), so a fallback
    // to it could only fail too.
    fn default() -> Self { Self { model: AZURE_MODELS[0].into(), fallback: AZURE_MODELS[1].into() } }
}

impl Settings {
    /// Reads the file; a missing or unreadable file is the default, a v1 file is upgraded.
    pub fn load(path: &Path) -> Settings {
        let Ok(text) = fs::read_to_string(path) else { return Settings::default() };
        Settings::parse(&text)
    }

    pub fn parse(text: &str) -> Settings {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else { return Settings::default() };
        let version = value.get("version").and_then(|v| v.as_u64()).unwrap_or(1);
        if version < 2 {
            return Settings::default();
        }
        let mut s: Settings = serde_json::from_value(value).unwrap_or_default();
        s.version = VERSION;
        s
    }

    /// Atomic: written next to the file, then renamed over it. Owner-only
    /// (0600) like credentials.env: it holds no secret today, but it is the
    /// file a future one would land in, and it was world-readable
    /// (2026-09-25).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        use std::io::Write;
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let tmp = path.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        {
            let mut f = fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
            f.write_all(text.as_bytes()).map_err(|e| format!("{}: {e}", tmp.display()))?;
        }
        fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The press chain the services take: "model" or "model,fallback".
    pub fn press_chain(&self) -> String {
        let fallback = self.press.fallback.trim();
        if fallback.is_empty() || fallback == self.press.model.trim() {
            self.press.model.trim().to_string()
        } else {
            format!("{},{}", self.press.model.trim(), fallback)
        }
    }

    /// How much the press model thinks before it answers: GPT-5 mini is
    /// chosen as "mini with low reasoning" (2026-09-29); every other model
    /// keeps the minimal effort it always had (a non-reasoning model ignores it).
    pub fn press_effort(&self) -> &'static str {
        if self.press.model.trim() == "azure/gpt-5-mini" { "low" } else { "minimal" }
    }

    /// The study condition in force, or None with study mode off (or a
    /// condition this build does not know, which is treated as off).
    pub fn study_condition(&self) -> Option<&str> {
        let c = self.study.condition.trim();
        (self.study.enabled && STUDY_CONDITIONS.contains(&c)).then_some(c)
    }

    /// Whether help is offered unasked outside the study: the everyday
    /// switch, which study mode overrides with its own condition.
    pub fn proactive_on(&self) -> bool {
        self.proactive.enabled && self.study_condition().is_none()
    }

    /// Whether the press key works: always, except in the study's chat and
    /// proactive conditions, where the tool under test is the only way in.
    pub fn press_key_on(&self) -> bool {
        !matches!(self.study_condition(), Some("chat") | Some("proactive"))
    }

    /// Phase 1 of the study: the wizard answers in place of the model. Only
    /// with study mode on (and a known condition).
    pub fn wizard_on(&self) -> bool {
        self.study_condition().is_some() && self.study.wizard
    }

    /// Whether a press can hear anything: audio capture is on, or the wizard
    /// answers and nothing needs to be heard.
    pub fn press_can_hear(&self) -> bool {
        self.capture.audio_mic || self.capture.audio_system || self.wizard_on()
    }

    /// Whether any selected model runs on Ollama.
    pub fn needs_ollama(&self) -> bool {
        [self.writer.model.as_str(), self.press.model.as_str(), self.press.fallback.as_str()].iter().any(|m| is_local(m))
    }

    pub fn capture_on(&self) -> bool {
        self.capture.screen || self.capture.audio_mic || self.capture.audio_system
    }
}

pub fn is_local(model: &str) -> bool {
    let m = model.trim();
    m.starts_with("ollama_chat/") || m.starts_with("ollama/")
}

/// The Ollama tag of a local model ("ollama_chat/gemma3:4b" -> "gemma3:4b").
pub fn ollama_tag(model: &str) -> Option<&str> {
    model.trim().strip_prefix("ollama_chat/").or_else(|| model.trim().strip_prefix("ollama/"))
}

// ---- credentials -------------------------------------------------------------

/// `credentials.env`: `KEY=value` lines (an optional `export`, quotes, `#`
/// comments), kept at mode 0600. Only the AZURE_* keys are shown in the UI;
/// every line is passed to the services.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Credentials {
    pub lines: Vec<(String, String)>,
}

impl Credentials {
    pub fn parse(text: &str) -> Credentials {
        let mut lines = Vec::new();
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line.strip_prefix("export ").unwrap_or(line).trim();
            let Some((k, v)) = line.split_once('=') else { continue };
            let k = k.trim();
            let valid = k.chars().next().map(|c| c.is_ascii_alphabetic() || c == '_').unwrap_or(false) && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if !valid {
                continue;
            }
            let mut v = v.trim().to_string();
            if v.len() >= 2 && ((v.starts_with('"') && v.ends_with('"')) || (v.starts_with('\'') && v.ends_with('\''))) {
                v = v[1..v.len() - 1].to_string();
            }
            lines.retain(|(key, _)| key != k);
            lines.push((k.to_string(), v));
        }
        Credentials { lines }
    }

    pub fn load(path: &Path) -> Credentials {
        fs::read_to_string(path).map(|t| Credentials::parse(&t)).unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let text: String = self.lines.iter().map(|(k, v)| format!("{k}={v}\n")).collect();
        let tmp = path.with_extension("env.tmp");
        {
            use std::io::Write;
            let mut f = fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
            f.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.lines.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn set(&mut self, key: &str, value: &str) {
        self.lines.retain(|(k, _)| k != key);
        if !value.trim().is_empty() {
            self.lines.push((key.to_string(), value.trim().to_string()));
        }
    }

    pub fn has_azure(&self) -> bool {
        self.get("AZURE_API_KEY").map(|v| !v.is_empty()).unwrap_or(false) && self.get("AZURE_API_BASE").map(|v| !v.is_empty()).unwrap_or(false)
    }

    /// The key with all but the last four characters hidden, for the UI.
    pub fn masked(value: &str) -> String {
        let n = value.chars().count();
        if n <= 4 { return "•".repeat(n); }
        format!("{}{}", "•".repeat(n.min(12)), value.chars().skip(n - 4).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freshness_is_nightly_unless_chosen() {
        assert_eq!(Settings::default().memory.freshness, "nightly");
        let s: Settings = serde_json::from_str(r#"{"version": 2, "memory": {"writing": true, "retention_days": 30}}"#).unwrap();
        assert_eq!(s.memory.freshness, "nightly");
        let s: Settings = serde_json::from_str(r#"{"version": 2, "memory": {"freshness": "live"}}"#).unwrap();
        assert_eq!(s.memory.freshness, "live");
    }

    #[test]
    fn password_managers_are_never_captured_unless_the_user_says_so() {
        assert!(Settings::default().capture.excluded_apps.iter().any(|a| a == "Passwords"));
        assert!(Settings::default().capture.excluded_apps.iter().any(|a| a == "Keychain Access"));
        // Additive: a file written before the field gets the defaults.
        let s = Settings::parse(r#"{"version": 2, "capture": {"screen": true}}"#);
        assert_eq!(s.capture.excluded_apps, Settings::default().capture.excluded_apps);
        assert!(s.capture.screen);
        // An explicit empty list is a choice, not a missing field.
        let s = Settings::parse(r#"{"version": 2, "capture": {"excluded_apps": []}}"#);
        assert!(s.capture.excluded_apps.is_empty());
        let s = Settings::parse(r#"{"version": 2, "capture": {"excluded_apps": ["Passwords", "Signal"]}}"#);
        assert_eq!(s.capture.excluded_apps, vec!["Passwords", "Signal"]);
    }

    #[test]
    fn the_press_hotkey_is_the_old_hard_coded_one_until_changed() {
        // Additive: a file written before the hotkey was a setting keeps
        // pressing with the combination that used to be compiled in.
        assert_eq!(Settings::default().hotkeys.press, DEFAULT_PRESS_HOTKEY);
        let s = Settings::parse(r#"{"version": 2, "capture": {"audio_mic": true}}"#);
        assert_eq!(s.hotkeys.press, DEFAULT_PRESS_HOTKEY);

        let s = Settings::parse(r#"{"version": 2, "hotkeys": {"press": "Super+Shift+K"}}"#);
        assert_eq!(s.hotkeys.press, "Super+Shift+K");

        // Empty is a real choice: no hotkey at all.
        let s = Settings::parse(r#"{"version": 2, "hotkeys": {"press": ""}}"#);
        assert_eq!(s.hotkeys.press, "");

        let mut chosen = Settings::default();
        chosen.hotkeys.press = "Control+Shift+P".into();
        assert_eq!(Settings::parse(&serde_json::to_string(&chosen).unwrap()), chosen);
    }

    #[test]
    fn the_microphone_is_the_system_default_unless_chosen() {
        // Additive: a file written before mic_device existed round-trips as "".
        assert_eq!(Settings::default().capture.mic_device, "");
        let s = Settings::parse(r#"{"version": 2, "capture": {"audio_mic": true, "audio_system": false, "screen": false}}"#);
        assert!(s.capture.audio_mic && s.capture.mic_device.is_empty());
        let s = Settings::parse(r#"{"version": 2, "capture": {"audio_mic": true, "mic_device": "Shure MV7"}}"#);
        assert_eq!(s.capture.mic_device, "Shure MV7");
        let mut chosen = Settings::default();
        chosen.capture.mic_device = "Shure MV7".into();
        assert_eq!(Settings::parse(&serde_json::to_string(&chosen).unwrap()), chosen);
    }

    #[test]
    fn the_theme_is_light_unless_chosen() {
        assert_eq!(Settings::default().ui.theme, "light");
        let s: Settings = serde_json::from_str(r#"{"version": 2, "ui": {"show_json": true}}"#).unwrap();
        assert_eq!((s.ui.show_json, s.ui.theme.as_str()), (true, "light"));
        let s: Settings = serde_json::from_str(r#"{"version": 2, "ui": {"theme": "futuristic"}}"#).unwrap();
        assert_eq!(s.ui.theme, "futuristic");
    }

    #[test]
    fn study_mode_is_off_by_default_and_old_files_read_back_off() {
        let s = Settings::default();
        assert!(!s.study.enabled && s.study_condition().is_none() && s.press_key_on());
        let old = Settings::parse(r#"{"version": 2, "hotkeys": {"press": "Super+Shift+K"}}"#);
        assert!(!old.study.enabled && old.press_key_on());
        let mut on = Settings::default();
        on.study.enabled = true;
        assert_eq!(on.study_condition(), Some("press"));
        assert!(on.press_key_on());
        on.study.condition = "chat".into();
        assert!(!on.press_key_on());
        on.study.condition = "proactive".into();
        assert!(!on.press_key_on());
        on.study.condition = "nonsense".into();
        assert!(on.study_condition().is_none() && on.press_key_on());
    }

    #[test]
    fn the_wizard_is_off_unless_study_mode_and_the_switch_are_both_on() {
        let s = Settings::default();
        assert!(!s.wizard_on() && !s.press_can_hear());
        let old = Settings::parse(r#"{"version": 2, "study": {"enabled": true, "participant": "p01", "condition": "press"}}"#);
        assert!(!old.wizard_on() && old.study.wizard_token.is_empty(), "a file written before the switch reads back off");
        let mut on = Settings::default();
        on.study.wizard = true;
        assert!(!on.wizard_on(), "the switch alone, with study mode off, changes nothing");
        on.study.enabled = true;
        assert!(on.wizard_on() && on.press_can_hear(), "a press can be answered with no microphone");
        on.study.condition = "nonsense".into();
        assert!(!on.wizard_on());
    }

    #[test]
    fn default_is_silent_with_a_local_writer_and_mini_press() {
        let s = Settings::default();
        assert!(!s.capture_on());
        assert!(s.memory.writing);
        assert_eq!(s.writer.model, "ollama_chat/gemma3:4b");
        assert_eq!(s.press_chain(), "azure/gpt-5-mini,azure/gpt-5-nano");
        assert_eq!(s.press_effort(), "low");
        let mut nano = Settings::default();
        nano.press.model = "azure/gpt-5-nano".into();
        assert_eq!(nano.press_effort(), "minimal");
        assert!(s.needs_ollama());
    }

    #[test]
    fn v1_file_is_upgraded() {
        let s = Settings::parse(r#"{"airpods": true}"#);
        assert_eq!(s, Settings::default());
        // a v2 file that still has the removed AirPods section reads fine
        let old = Settings::parse(r#"{"version": 2, "airpods": {"enabled": true, "single": "press"}, "ui": {"theme": "dark"}}"#);
        assert_eq!(old.ui.theme, "dark");
        assert_eq!(Settings::parse("not json"), Settings::default());
    }

    #[test]
    fn v2_round_trips_and_tolerates_missing_fields() {
        let mut s = Settings::default();
        s.capture.screen = true;
        s.press.model = "ollama_chat/qwen3:8b".into();
        s.press.fallback = String::new();
        let text = serde_json::to_string(&s).unwrap();
        assert_eq!(Settings::parse(&text), s);
        assert_eq!(s.press_chain(), "ollama_chat/qwen3:8b");
        let partial = Settings::parse(r#"{"version": 2, "capture": {"audio_mic": true}}"#);
        assert!(partial.capture.audio_mic && !partial.capture.screen);
        assert_eq!(partial.writer.model, "ollama_chat/gemma3:4b");
    }

    #[test]
    fn save_is_atomic_and_readable() {
        let dir = std::env::temp_dir().join(format!("proninv-settings-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("settings.json");
        let mut s = Settings::default();
        s.memory.writing = false;
        s.save(&path).unwrap();
        assert!(!path.with_extension("json.tmp").exists());
        assert_eq!(Settings::load(&path), s);
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600, "owner-only, like credentials.env");
        s.save(&path).unwrap();   // a rewrite over an existing file keeps it that way
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    }

    #[test]
    fn credentials_parse_env_lines() {
        let c = Credentials::parse("# azure\nexport AZURE_API_KEY=\"abc123\"\nAZURE_API_BASE='https://x.openai.azure.com'\nAZURE_API_VERSION=2025-01-01\nbad line\n1BAD=x\nAZURE_API_KEY=override\n");
        assert_eq!(c.get("AZURE_API_KEY"), Some("override"));
        assert_eq!(c.get("AZURE_API_BASE"), Some("https://x.openai.azure.com"));
        assert_eq!(c.lines.len(), 3);
        assert!(c.has_azure());
        assert_eq!(Credentials::masked("sk-1234567890abcdef"), "••••••••••••cdef");
    }

    #[test]
    fn credentials_save_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("proninv-creds-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("credentials.env");
        let mut c = Credentials::default();
        c.set("AZURE_API_KEY", " k ");
        c.set("AZURE_API_BASE", "https://b");
        c.set("AZURE_API_BASE", "");
        c.save(&path).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(Credentials::load(&path).lines, vec![("AZURE_API_KEY".to_string(), "k".to_string())]);
    }
}
