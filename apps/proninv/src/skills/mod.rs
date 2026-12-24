//! Host skills: what proninv can actually do on the Mac once a proposal is
//! confirmed. The assistant composes proposals (services/assistant's skills:
//! calendar, email, messaging) and records every confirm, but it runs in
//! Docker and executes nothing -- confirm first, never auto. Each `HostSkill`
//! here is the other half of one of those: it knows the component's fields,
//! says which of them the user must still supply when the proposal left
//! them empty, and executes through AppleScript.
//!
//! Adding a tool = one file implementing `HostSkill`, one line in `all()`.

use std::process::Command;

use serde::Serialize;
use serde_json::Value;

pub mod calendar;
pub mod mail;
pub mod messages;
pub mod notes;
pub mod reminders;

/// A field the user has to fill before the skill can run.
#[derive(Serialize, Clone)]
pub struct Needed {
    pub field: String,
    pub label: String,
    /// "datetime" | "text" | "email"
    pub kind: String,
    pub default: Option<String>,
}

#[derive(Serialize)]
pub struct Outcome {
    pub executed: bool,
    pub summary: String,
}

#[derive(Serialize)]
pub struct SkillInfo {
    pub component: String,
    pub description: String,
}

pub trait HostSkill: Send + Sync {
    /// Why this Mac would refuse to run it, checked before the assistant
    /// records a decision (2026-09-23: a draft Calendar rejects for having
    /// no title had already been logged as approved). `Ok(())` means the
    /// skill will at least start.
    fn check(&self, content: &Value) -> Result<(), String> {
        let _ = content;
        Ok(())
    }

    /// The assistant's component name this executes (`CalendarEvent`, ...).
    fn component(&self) -> &'static str;
    fn description(&self) -> &'static str;
    /// Fields the proposal left empty that the user must supply.
    fn needed(&self, content: &Value) -> Vec<Needed>;
    /// Run it. `content` is the proposal's content with the user's
    /// overrides merged in.
    fn execute(&self, content: &Value) -> Result<Outcome, String>;
}

pub fn all() -> Vec<Box<dyn HostSkill>> {
    vec![
        Box::new(calendar::CalendarSkill),
        Box::new(mail::MailSkill),
        Box::new(messages::MessagesSkill),
        Box::new(notes::NotesSkill),
        Box::new(reminders::RemindersSkill),
    ]
}

pub fn find(component: &str) -> Option<Box<dyn HostSkill>> {
    all().into_iter().find(|s| s.component().eq_ignore_ascii_case(component))
}

pub fn infos() -> Vec<SkillInfo> {
    all().iter().map(|s| SkillInfo { component: s.component().to_string(), description: s.description().to_string() }).collect()
}

/// PRONINV_SKILLS_DRY_RUN=1: a skill prepares its script and reports it
/// instead of running it (the bundle smoke confirms a mail and a note
/// without opening Mail.app or Notes.app on the build Mac).
pub(crate) fn dry_run() -> bool {
    matches!(std::env::var("PRONINV_SKILLS_DRY_RUN").ok().as_deref(), Some("1") | Some("true") | Some("yes"))
}

/// Run an AppleScript; stdout on success, the script's error on failure.
pub(crate) fn osascript(script: &str) -> Result<String, String> {
    let out = Command::new("/usr/bin/osascript").arg("-e").arg(script).output().map_err(|e| format!("osascript: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

/// The reply is checked against what was asked: every skill's script ends by
/// returning the object it made (a draft's id, a note's name, an event's
/// summary). An empty return means the app ran the script and made nothing,
/// and that must not be reported as "opened in Mail" (2026-09-27).
pub(crate) fn made_or_err(app: &str, made: String) -> Result<String, String> {
    if made.trim().is_empty() {
        Err(format!("{app} ran the script but returned nothing: nothing was created"))
    } else {
        Ok(made)
    }
}

/// Quote a string for AppleScript source.
pub(crate) fn quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

pub(crate) fn text(content: &Value, key: &str) -> String {
    content.get(key).and_then(|v| v.as_str()).unwrap_or("").trim().to_string()
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_applescript_that_returns_nothing_is_a_failure_not_a_success() {
        assert_eq!(super::made_or_err("Mail", "outgoing message id 12".into()).unwrap(), "outgoing message id 12");
        let e = super::made_or_err("Mail", "   ".into()).unwrap_err();
        assert!(e.contains("Mail") && e.contains("nothing was created"), "{e}");
    }
}
