//! Note -> a note in Notes.app, in the folder the proposal names (created
//! when missing) or the default account, opened so the user sees it where
//! it landed.

use serde_json::Value;

use super::{dry_run, made_or_err, osascript, quote, text, HostSkill, Needed, Outcome};

pub struct NotesSkill;

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// The AppleScript for this content, or why it cannot be built.
pub(crate) fn script(content: &Value) -> Result<String, String> {
    let title = text(content, "title");
    let body = text(content, "body");
    if title.is_empty() && body.is_empty() {
        return Err("the note is empty".into());
    }
    let name = if title.is_empty() { body.lines().next().unwrap_or("note").to_string() } else { title };
    // Notes renders HTML bodies; the first line becomes the title.
    let html = format!("<div><h1>{}</h1></div><div>{}</div>", esc(&name), body.lines().map(esc).collect::<Vec<_>>().join("<br>"));
    let folder = text(content, "folder");
    let target = if folder.is_empty() {
        "  set target to default account\n".to_string()
    } else {
        format!(
            "  tell default account\n    if not (exists folder {f}) then make new folder with properties {{name:{f}}}\n    set target to folder {f}\n  end tell\n",
            f = quote(&folder)
        )
    };
    Ok(format!(
        "tell application \"Notes\"\n{target}  set n to make new note at target with properties {{name:{n}, body:{b}}}\n  activate\n  show n\n  return name of n\nend tell",
        n = quote(&name), b = quote(&html),
    ))
}

impl HostSkill for NotesSkill {
    fn component(&self) -> &'static str { "Note" }
    fn description(&self) -> &'static str { "a note in Notes.app, in the named folder or the default account, shown after it is created" }

    fn needed(&self, content: &Value) -> Vec<Needed> {
        if text(content, "title").is_empty() && text(content, "body").is_empty() {
            vec![Needed { field: "title".into(), label: "Title".into(), kind: "text".into(), default: None }]
        } else {
            vec![]
        }
    }

    fn check(&self, content: &Value) -> Result<(), String> {
        script(content).map(|_| ())
    }

    fn execute(&self, content: &Value) -> Result<Outcome, String> {
        let script = script(content)?;
        if dry_run() {
            return Ok(Outcome { executed: false, summary: format!("dry run — would run:\n{script}") });
        }
        let made = made_or_err("Notes", osascript(&script)?)?;
        Ok(Outcome { executed: true, summary: format!("note '{made}' created in Notes") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_note_goes_to_its_folder_which_is_created_when_missing() {
        let s = script(&json!({"title": "ELIZA", "body": "keywords & transforms\nflips pronouns", "folder": "MITA"})).unwrap();
        assert!(s.contains("if not (exists folder \"MITA\") then make new folder with properties {name:\"MITA\"}"));
        assert!(s.contains("set target to folder \"MITA\"") && s.contains("make new note at target"));
        assert!(s.contains("keywords &amp; transforms<br>flips pronouns") && s.contains("name:\"ELIZA\""));
    }

    #[test]
    fn without_a_folder_the_default_account_and_without_a_title_the_first_line() {
        let s = script(&json!({"body": "first line\nsecond"})).unwrap();
        assert!(s.contains("set target to default account") && s.contains("name:\"first line\""));
        assert_eq!(script(&json!({})).unwrap_err(), "the note is empty");
        assert_eq!(NotesSkill.needed(&json!({}))[0].field, "title");
        assert!(NotesSkill.needed(&json!({"body": "x"})).is_empty());
    }
}
