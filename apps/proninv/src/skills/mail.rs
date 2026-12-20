//! EmailDraft -> a draft opened in Mail.app for the user to read and send.
//! Never sent from here: the confirm gate is editable, and a message that
//! leaves the machine is the one thing the user must do themselves. Every
//! recipient list (to, cc, bcc) is passed on; a name without an address is
//! left out, since Mail cannot resolve it from a script.

use serde_json::Value;

use super::{dry_run, made_or_err, osascript, quote, text, HostSkill, Needed, Outcome};

pub struct MailSkill;

fn addresses(content: &Value, key: &str) -> Vec<String> {
    let items: Vec<String> = match content.get(key) {
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str()).map(|s| s.trim().to_string()).collect(),
        Some(Value::String(s)) => s.split(',').map(|s| s.trim().to_string()).collect(),
        _ => vec![],
    };
    items.into_iter().filter(|s| s.contains('@')).collect()
}

/// The AppleScript for this content, or why it cannot be built.
pub(crate) fn script(content: &Value) -> Result<String, String> {
    let to = addresses(content, "to");
    if to.is_empty() {
        return Err("a recipient address is needed".into());
    }
    let subject = text(content, "subject");
    let body = text(content, "body");
    let mut recipients = String::new();
    for (kind, list) in [("to", to), ("cc", addresses(content, "cc")), ("bcc", addresses(content, "bcc"))] {
        for a in list {
            recipients.push_str(&format!("  tell m to make new {kind} recipient at end of {kind} recipients with properties {{address:{}}}\n", quote(&a)));
        }
    }
    Ok(format!(
        "tell application \"Mail\"\n  set m to make new outgoing message with properties {{subject:{s}, content:{b}, visible:true}}\n{recipients}  activate\n  return subject of m\nend tell",
        s = quote(&subject), b = quote(&body),
    ))
}

impl HostSkill for MailSkill {
    fn component(&self) -> &'static str { "EmailDraft" }
    fn description(&self) -> &'static str { "a draft in Mail.app with to, cc and bcc, opened for review; never sent" }

    fn needed(&self, content: &Value) -> Vec<Needed> {
        if !addresses(content, "to").is_empty() {
            return vec![];
        }
        let spoken = match content.get("to") {
            Some(Value::Array(a)) => a.first().and_then(|x| x.as_str()).map(str::to_string),
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        };
        vec![Needed { field: "to".into(), label: "To (address)".into(), kind: "email".into(), default: spoken }]
    }

    fn check(&self, content: &Value) -> Result<(), String> {
        script(content).map(|_| ())
    }

    fn execute(&self, content: &Value) -> Result<Outcome, String> {
        let script = script(content)?;
        if dry_run() {
            return Ok(Outcome { executed: false, summary: format!("dry run — would run:\n{script}") });
        }
        let made = made_or_err("Mail", osascript(&script)?)?;
        Ok(Outcome { executed: true, summary: format!("draft opened in Mail: {made} (not sent)") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn every_recipient_list_reaches_the_draft_and_names_without_addresses_do_not() {
        let s = script(&json!({"to": ["mirna@campus.example", "Sarah"], "cc": ["m.grecchi@campus.example"], "bcc": ["me@x.it"], "subject": "Q", "body": "Hi"})).unwrap();
        assert!(s.contains("make new to recipient at end of to recipients with properties {address:\"mirna@campus.example\"}"));
        assert!(s.contains("make new cc recipient at end of cc recipients with properties {address:\"m.grecchi@campus.example\"}"));
        assert!(s.contains("make new bcc recipient at end of bcc recipients with properties {address:\"me@x.it\"}"));
        assert!(!s.contains("Sarah") && s.contains("subject:\"Q\"") && s.contains("content:\"Hi\""));
    }

    // A recap body is multi-line prose with apostrophes and quotation marks
    // straight from a model. AppleScript string literals DO accept literal
    // newlines (verified with osascript, 2026-09-23), so the job of `quote`
    // is the backslash and the double quote -- and getting either wrong ends
    // the literal early and Mail opens a draft of the wrong thing, or none.
    #[test]
    fn a_body_of_real_prose_survives_quoting_intact() {
        let body = "Hi Mirna,\n\nHere\u{2019}s the recap:\n- \"turn-taking\" is the core structure\n- a path like C:\\Users\\x, and 100% \u{2014} done";
        let s = script(&json!({"to": ["m@campus.example"], "subject": "Recap \u{2014} \"MITA\"", "body": body})).unwrap();

        // the quotes inside the body are escaped, so the literal is not cut short
        assert!(s.contains("\\\"turn-taking\\\""), "inner quotes must be escaped: {s}");
        // the backslashes are doubled
        assert!(s.contains("C:\\\\Users\\\\x"), "backslashes must be doubled: {s}");
        // newlines are passed through, not turned into a literal \n
        assert!(s.contains("Hi Mirna,\n"), "a real newline must stay a newline");
        assert!(!s.contains("\\\\n- "), "a newline must not become a literal backslash-n");
        // unicode the model actually emits survives untouched
        assert!(s.contains("Here\u{2019}s") && s.contains("\u{2014}"));
        // and every quote in the script is balanced, which is what "the
        // literal did not end early" means in practice
        assert_eq!(unescaped_quotes(&s) % 2, 0, "unbalanced quotes: {s}");
    }

    #[test]
    fn a_body_that_is_only_a_quote_cannot_end_the_literal() {
        let s = script(&json!({"to": ["m@campus.example"], "subject": "\"", "body": "\"\"\""})).unwrap();
        assert_eq!(unescaped_quotes(&s) % 2, 0, "unbalanced quotes: {s}");
    }

    /// Double quotes that AppleScript would treat as delimiters -- i.e. not
    /// preceded by an odd number of backslashes.
    fn unescaped_quotes(s: &str) -> usize {
        let b: Vec<char> = s.chars().collect();
        let mut n = 0;
        for (i, c) in b.iter().enumerate() {
            if *c != '"' { continue; }
            let mut slashes = 0;
            let mut j = i;
            while j > 0 && b[j - 1] == '\\' { slashes += 1; j -= 1; }
            if slashes % 2 == 0 { n += 1; }
        }
        n
    }

    #[test]
    fn a_draft_without_any_address_asks_for_one_with_the_spoken_name_as_default() {
        assert_eq!(script(&json!({"to": ["sarah"], "subject": "x", "body": "y"})).unwrap_err(), "a recipient address is needed");
        let n = MailSkill.needed(&json!({"to": ["sarah"], "subject": "x", "body": "y"}));
        assert_eq!((n[0].field.as_str(), n[0].default.as_deref()), ("to", Some("sarah")));
        assert!(MailSkill.needed(&json!({"to": ["a@b.c"]})).is_empty());
    }
}
