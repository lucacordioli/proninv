//! Checklist -> reminders in Reminders.app: one reminder per approved item,
//! in the list the checklist's title names (created when missing) or the
//! default list, an item ticked on the card saved as completed. The list is
//! shown afterwards so the user sees where the items landed.
//!
//! The host half of the assistant's Checklist capability
//! (services/assistant/extensions/checklist.py; scenario C1 of the
//! architectural validation).

use serde_json::Value;

use super::{dry_run, made_or_err, osascript, quote, text, HostSkill, Needed, Outcome};

pub struct RemindersSkill;

/// The items that have a text, as (text, done): each is an object `{text, done}`.
fn items(content: &Value) -> Vec<(String, bool)> {
    let Some(Value::Array(list)) = content.get("items") else { return vec![] };
    list.iter()
        .map(|item| (text(item, "text"), item.get("done").and_then(|d| d.as_bool()).unwrap_or(false)))
        .filter(|(t, _)| !t.is_empty())
        .collect()
}

/// The AppleScript for this content, or why it cannot be built. It returns
/// "<how many reminders it made> in <the list's name>", which `execute`
/// checks against the number of items.
pub(crate) fn script(content: &Value) -> Result<String, String> {
    let items = items(content);
    if items.is_empty() {
        return Err("the checklist has no items".into());
    }
    let title = text(content, "title");
    let target = if title.is_empty() {
        "  set target to default list\n".to_string()
    } else {
        format!("  if not (exists list {t}) then make new list with properties {{name:{t}}}\n  set target to list {t}\n", t = quote(&title))
    };
    let mut made = String::new();
    for (item, done) in &items {
        made.push_str(&format!(
            "  tell target to make new reminder with properties {{name:{n}, completed:{done}}}\n  set made to made + 1\n",
            n = quote(item),
        ));
    }
    Ok(format!(
        "tell application \"Reminders\"\n{target}  set made to 0\n{made}  activate\n  show target\n  return (made as text) & \" in \" & (name of target)\nend tell"
    ))
}

/// How many reminders the script says it made ("3 in Release" -> 3).
fn made_count(reply: &str) -> Option<usize> {
    reply.split_whitespace().next().and_then(|n| n.parse().ok())
}

impl HostSkill for RemindersSkill {
    fn component(&self) -> &'static str { "Checklist" }
    fn description(&self) -> &'static str { "one reminder per item in Reminders.app, in the list the title names or the default list, shown after they are created" }

    fn needed(&self, content: &Value) -> Vec<Needed> {
        // A list cannot be asked for in one text field: the items are edited
        // on the card (ui/card.js, a nested list), and `check` refuses a
        // checklist without any.
        let _ = content;
        vec![]
    }

    fn check(&self, content: &Value) -> Result<(), String> {
        script(content).map(|_| ())
    }

    fn execute(&self, content: &Value) -> Result<Outcome, String> {
        let script = script(content)?;
        if dry_run() {
            return Ok(Outcome { executed: false, summary: format!("dry run — would run:\n{script}") });
        }
        let reply = made_or_err("Reminders", osascript(&script)?)?;
        // The reply is checked against what was asked: every approved item, not some of them.
        let asked = items(content).len();
        match made_count(&reply) {
            Some(n) if n == asked => Ok(Outcome { executed: true, summary: format!("{n} reminder{} saved in Reminders: {reply}", if n == 1 { "" } else { "s" }) }),
            _ => Err(format!("Reminders was asked for {asked} reminders and answered '{reply}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn release() -> Value {
        json!({"title": "Release", "items": [
            {"text": "Update the changelog", "done": true},
            {"text": "Tag the \"2.1\" build", "done": false},
            {"text": "Notify the team"},
        ]})
    }

    #[test]
    fn each_item_is_one_reminder_in_the_list_the_title_names() {
        let s = script(&release()).unwrap();
        assert!(s.contains("if not (exists list \"Release\") then make new list with properties {name:\"Release\"}"));
        assert!(s.contains("set target to list \"Release\""));
        assert_eq!(s.matches("tell target to make new reminder").count(), 3);
        assert!(s.contains("{name:\"Update the changelog\", completed:true}"), "a ticked item is saved as completed: {s}");
        assert!(s.contains("{name:\"Tag the \\\"2.1\\\" build\", completed:false}"), "quotes are escaped: {s}");
        assert!(s.contains("{name:\"Notify the team\", completed:false}"), "an item with no flag is not done");
        assert!(s.contains("return (made as text) & \" in \" & (name of target)"));
    }

    #[test]
    fn without_a_title_the_default_list_and_blank_items_are_left_out() {
        let s = script(&json!({"items": [{"text": "  "}, {"text": "Buy milk", "done": false}, {"text": "Call the bank"}]})).unwrap();
        assert!(s.contains("set target to default list") && !s.contains("make new list"));
        assert_eq!(s.matches("make new reminder").count(), 2);
        assert!(s.contains("name:\"Buy milk\"") && s.contains("name:\"Call the bank\""));
    }

    #[test]
    fn a_checklist_with_no_items_is_refused_before_anything_is_recorded() {
        for empty in [json!({"title": "Release"}), json!({"title": "Release", "items": []}), json!({"title": "Release", "items": [{"text": ""}]})] {
            assert_eq!(RemindersSkill.check(&empty).unwrap_err(), "the checklist has no items");
        }
        assert!(RemindersSkill.check(&release()).is_ok());
        assert!(RemindersSkill.needed(&release()).is_empty());
    }

    #[test]
    fn the_reply_says_how_many_reminders_were_made() {
        assert_eq!(made_count("3 in Release"), Some(3));
        assert_eq!(made_count("Release"), None);
        assert_eq!(made_count(""), None);
    }

    #[test]
    fn the_skill_is_registered_under_the_assistants_component_name() {
        assert_eq!(super::super::find("Checklist").map(|s| s.component()), Some("Checklist"));
        assert_eq!(super::super::find("checklist").map(|s| s.component()), Some("Checklist"));
    }

    #[test]
    fn a_dry_run_reports_the_script_and_runs_nothing() {
        std::env::set_var("PRONINV_SKILLS_DRY_RUN", "1");
        let done = RemindersSkill.execute(&release()).unwrap();
        std::env::remove_var("PRONINV_SKILLS_DRY_RUN");
        assert!(!done.executed);
        assert!(done.summary.starts_with("dry run — would run:\ntell application \"Reminders\""), "{}", done.summary);
    }
}
