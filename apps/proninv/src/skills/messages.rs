//! Message -> Messages.app with the conversation opened and the text
//! prefilled, not sent: the user reads it and presses send themselves.

use serde_json::Value;

use super::{text, HostSkill, Needed, Outcome};

pub struct MessagesSkill;

fn is_handle(s: &str) -> bool {
    s.contains('@') || s.chars().filter(|c| c.is_ascii_digit()).count() >= 7
}

fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

impl HostSkill for MessagesSkill {
    fn component(&self) -> &'static str { "Message" }
    fn description(&self) -> &'static str { "opens the conversation in Messages.app with the text prefilled (not sent)" }

    fn needed(&self, content: &Value) -> Vec<Needed> {
        let to = text(content, "to");
        if is_handle(&to) { vec![] } else {
            vec![Needed { field: "to".into(), label: "To (number or Apple ID)".into(), kind: "text".into(), default: Some(to) }]
        }
    }

    fn check(&self, content: &Value) -> Result<(), String> {
        if is_handle(&text(content, "to")) { Ok(()) } else { Err("a phone number or Apple ID is needed".into()) }
    }

    fn execute(&self, content: &Value) -> Result<Outcome, String> {
        let to = text(content, "to");
        if !is_handle(&to) { return Err("a phone number or Apple ID is needed".into()); }
        let body = text(content, "text");
        let url = format!("sms:{}&body={}", url_encode(&to), url_encode(&body));
        let ok = std::process::Command::new("/usr/bin/open").arg(&url).status().map_err(|e| e.to_string())?;
        if !ok.success() { return Err("Messages.app did not open".into()); }
        Ok(Outcome { executed: true, summary: format!("opened in Messages for {to}; the text is prefilled, not sent") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_handle_is_an_address_or_a_long_enough_number() {
        assert!(is_handle("a@b.c") && is_handle("+90 555 123 45 67") && is_handle("5551234"));
        assert!(!is_handle("Sarah") && !is_handle("555 12"));
    }

    #[test]
    fn a_name_without_a_handle_is_refused_before_anything_is_recorded() {
        assert_eq!(MessagesSkill.check(&json!({"to": "Sarah", "text": "hi"})).unwrap_err(), "a phone number or Apple ID is needed");
        assert!(MessagesSkill.check(&json!({"to": "a@b.c", "text": "hi"})).is_ok());
        let n = MessagesSkill.needed(&json!({"to": "Sarah"}));
        assert_eq!((n[0].field.as_str(), n[0].default.as_deref()), ("to", Some("Sarah")));
        assert!(MessagesSkill.needed(&json!({"to": "a@b.c"})).is_empty());
    }

    #[test]
    fn the_text_is_url_encoded_for_the_sms_scheme() {
        assert_eq!(url_encode("hi there & co"), "hi%20there%20%26%20co");
    }
}
