//! CalendarEvent -> an event in Calendar.app, then shown there so the user
//! sees it where it landed and can move it or change its calendar. Confirm
//! in proninv is the decision; this is the deed. Every field the assistant
//! fills is passed on: start and end (with their UTC offset honoured), an
//! all-day flag, location, notes (Calendar's description), url, attendees
//! and the calendar to file it in. No alarm: Calendar's own defaults apply.

use serde_json::Value;

use super::{dry_run, made_or_err, osascript, quote, text, HostSkill, Needed, Outcome};

pub struct CalendarSkill;

/// A parsed ISO 8601 time: civil components plus the UTC offset when given.
#[derive(Debug, PartialEq, Clone, Copy)]
pub(crate) struct Parsed {
    pub y: i64,
    pub m: i64,
    pub d: i64,
    pub h: i64,
    pub min: i64,
    /// Seconds east of UTC; None for a wall-clock time (read as the Mac's local time).
    pub offset: Option<i64>,
}

/// "2026-09-16T09:00", "2026-09-16T09:00:00+03:00", "...Z", or a bare date (00:00).
pub(crate) fn parse(s: &str) -> Option<Parsed> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (date, time) = match s.split_once('T') {
        Some(parts) => parts,
        None => (s, "00:00"),
    };
    let mut d = date.split('-');
    let (y, m, day): (i64, i64, i64) = (d.next()?.parse().ok()?, d.next()?.parse().ok()?, d.next()?.parse().ok()?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&day) {
        return None;
    }
    let (clock, offset) = if let Some(t) = time.strip_suffix('Z') {
        (t, Some(0))
    } else if let Some(at) = time.rfind(['+', '-']) {
        let (t, off) = time.split_at(at);
        let sign = if off.starts_with('-') { -1 } else { 1 };
        let mut o = off[1..].split(':');
        let oh: i64 = o.next()?.parse().ok()?;
        let om: i64 = o.next().unwrap_or("0").parse().ok()?;
        (t, Some(sign * (oh * 3600 + om * 60)))
    } else {
        (time, None)
    };
    let mut t = clock.split(':');
    let (h, min): (i64, i64) = (t.next()?.parse().ok()?, t.next()?.parse().ok()?);
    if !(0..24).contains(&h) || !(0..60).contains(&min) {
        return None;
    }
    Some(Parsed { y, m, d: day, h, min, offset })
}

// Civil <-> days since 1970-01-01 (Howard Hinnant's algorithms).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The same instant as UTC civil components.
pub(crate) fn to_utc(p: Parsed) -> Parsed {
    let Some(off) = p.offset else { return p };
    let secs = days_from_civil(p.y, p.m, p.d) * 86_400 + p.h * 3600 + p.min * 60 - off;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    Parsed { y, m, d, h: rem / 3600, min: (rem % 3600) / 60, offset: Some(0) }
}

fn default_start() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let out = std::process::Command::new("/bin/date").arg("-r").arg((now + 86_400).to_string()).arg("+%Y-%m-%dT09:00").output().ok();
    out.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty()).unwrap_or_default()
}

/// AppleScript that sets `var` to the parsed time. A time with an offset is
/// built from its UTC components and shifted by the Mac's own offset
/// (`time to GMT`), so 15:00+03:00 lands at 15:00 on an Istanbul Mac and at
/// 14:00 on a Milan one; a wall-clock time is taken as local.
pub(crate) fn as_date(var: &str, s: &str) -> Option<String> {
    let p = parse(s)?;
    let (c, shift) = if p.offset.is_some() { (to_utc(p), " + (time to GMT)") } else { (p, "") };
    let mut out = format!(
        "set {var} to current date\nset year of {var} to {y}\nset month of {var} to {m}\nset day of {var} to {d}\nset hours of {var} to {h}\nset minutes of {var} to {min}\nset seconds of {var} to 0\n",
        y = c.y, m = c.m, d = c.d, h = c.h, min = c.min,
    );
    if !shift.is_empty() {
        out.push_str(&format!("set {var} to {var}{shift}\n"));
    }
    Some(out)
}

fn list(content: &Value, key: &str) -> Vec<String> {
    match content.get(key) {
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        Some(Value::String(s)) if !s.trim().is_empty() => vec![s.trim().to_string()],
        _ => vec![],
    }
}

/// The AppleScript for this content, or why it cannot be built.
pub(crate) fn script(content: &Value) -> Result<String, String> {
    let title = text(content, "title");
    if title.is_empty() {
        return Err("the event has no title".into());
    }
    let all_day = content.get("all_day").and_then(|v| v.as_bool()).unwrap_or(false);
    let start_script = as_date("startDate", &text(content, "start")).ok_or("a start time is needed (YYYY-MM-DDTHH:MM)")?;
    let end_script = as_date("endDate", &text(content, "end"))
        .unwrap_or_else(|| if all_day { "set endDate to startDate + (1 * days)\n".to_string() } else { "set endDate to startDate + (60 * minutes)\n".to_string() });
    let mut props = vec![format!("summary:{}", quote(&title)), "start date:startDate".to_string(), "end date:endDate".to_string()];
    let location = text(content, "location");
    if !location.is_empty() {
        props.push(format!("location:{}", quote(&location)));
    }
    // Calendar's scripting cannot add invitees: `attendee`'s properties are
    // read-only in its dictionary (sdef, 2026-09-29), and `make new attendee`
    // failed the whole script after the event was made. The addresses go in
    // the description, where the person sees them and invites from Calendar.
    let invitees: Vec<String> = list(content, "attendees").into_iter().filter(|a| a.contains('@')).collect();
    let mut notes = text(content, "notes");
    if !invitees.is_empty() {
        let line = format!("Invitees: {}", invitees.join(", "));
        notes = if notes.is_empty() { line } else { format!("{notes}\n\n{line}") };
    }
    if !notes.is_empty() {
        props.push(format!("description:{}", quote(&notes)));
    }
    let url = text(content, "url");
    if !url.is_empty() {
        props.push(format!("url:{}", quote(&url)));
    }
    if all_day {
        props.push("allday event:true".to_string());
    }
    let calendar = text(content, "calendar");
    let pick = if calendar.is_empty() {
        "  set cal to first calendar whose writable is true\n".to_string()
    } else {
        format!(
            "  if exists calendar {c} then\n    set cal to calendar {c}\n  else\n    set cal to first calendar whose writable is true\n  end if\n",
            c = quote(&calendar)
        )
    };
    Ok(format!(
        "{start_script}{end_script}tell application \"Calendar\"\n{pick}  tell cal\n    set ev to make new event with properties {{{props}}}\n  end tell\n  activate\n  show ev\n  return (name of cal) & \" · \" & (start date of ev as string)\nend tell",
        props = props.join(", "),
    ))
}

impl HostSkill for CalendarSkill {
    fn component(&self) -> &'static str { "CalendarEvent" }
    fn description(&self) -> &'static str { "adds the event, with its notes, place, link and invitees (listed in its notes), to Calendar.app and shows it" }

    fn needed(&self, content: &Value) -> Vec<Needed> {
        let mut out = vec![];
        // Asked for because `script` rejects an empty one; it used to fail
        // only at Confirm, after the decision was recorded (2026-09-23).
        if text(content, "title").is_empty() {
            out.push(Needed { field: "title".into(), label: "Title".into(), kind: "text".into(), default: None });
        }
        if parse(&text(content, "start")).is_none() {
            out.push(Needed { field: "start".into(), label: "Start".into(), kind: "datetime".into(), default: Some(default_start()) });
        }
        out
    }

    fn check(&self, content: &Value) -> Result<(), String> {
        script(content).map(|_| ())
    }

    fn execute(&self, content: &Value) -> Result<Outcome, String> {
        let title = text(content, "title");
        let script = script(content)?;
        if dry_run() {
            return Ok(Outcome { executed: false, summary: format!("dry run — would run:\n{script}") });
        }
        let made = made_or_err("Calendar", osascript(&script)?)?;
        Ok(Outcome { executed: true, summary: format!("added '{title}' to calendar {made}; shown in Calendar") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn iso_times_parse_with_and_without_an_offset() {
        assert_eq!(parse("2026-09-24T14:15"), Some(Parsed { y: 2026, m: 9, d: 24, h: 14, min: 15, offset: None }));
        assert_eq!(parse("2026-09-24T14:15:00+03:00").unwrap().offset, Some(10_800));
        assert_eq!(parse("2026-09-24T14:15:00-05:30").unwrap().offset, Some(-(5 * 3600 + 1800)));
        assert_eq!(parse("2026-09-24T14:15:00Z").unwrap().offset, Some(0));
        assert_eq!(parse("2026-09-24").unwrap().h, 0);
        assert_eq!(parse("not a date"), None);
        assert_eq!(parse("2026-13-01T00:00"), None);
    }

    #[test]
    fn an_offset_time_becomes_the_same_instant_in_utc_across_midnight() {
        let p = parse("2026-09-24T01:30:00+03:00").unwrap();
        let u = to_utc(p);
        assert_eq!((u.y, u.m, u.d, u.h, u.min), (2026, 9, 23, 22, 30));
        let w = to_utc(parse("2026-12-31T23:00:00-02:00").unwrap());
        assert_eq!((w.y, w.m, w.d, w.h, w.min), (2027, 1, 1, 1, 0));
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(days_from_civil(2026, 9, 24)), (2026, 9, 24));
    }

    #[test]
    fn the_date_script_shifts_an_offset_time_by_the_macs_own_offset_and_leaves_wall_clock_alone() {
        let s = as_date("startDate", "2026-09-24T14:15:00+03:00").unwrap();
        assert!(s.contains("set hours of startDate to 11") && s.contains("set startDate to startDate + (time to GMT)"), "{s}");
        let w = as_date("startDate", "2026-09-24T14:15").unwrap();
        assert!(w.contains("set hours of startDate to 14") && !w.contains("time to GMT"));
    }

    #[test]
    fn the_script_carries_every_field() {
        let s = script(&json!({
            "title": "Try ELIZA", "start": "2026-09-24T13:00:00+03:00", "end": "2026-09-24T14:00:00+03:00",
            "location": "room 3.1", "notes": "flips pronouns\nturns statements into questions", "url": "https://x.y/eliza",
            "attendees": ["mirna@campus.example", "someone without address"], "calendar": "MITA", "all_day": false
        })).unwrap();
        assert!(s.contains("summary:\"Try ELIZA\"") && s.contains("location:\"room 3.1\""));
        // invitees go in the description: Calendar's scripting cannot add them
        assert!(s.contains("description:\"flips pronouns\nturns statements into questions\n\nInvitees: mirna@campus.example\""));
        assert!(!s.contains("make new attendee"));
        assert!(s.contains("url:\"https://x.y/eliza\"") && !s.contains("someone without address"));
        assert!(s.contains("if exists calendar \"MITA\"") && s.contains("set endDate to current date"));
        assert!(!s.contains("allday event") && !s.contains("alarm"));
    }

    #[test]
    fn defaults_an_hour_or_a_day_and_the_first_writable_calendar() {
        let s = script(&json!({"title": "Deadline", "start": "2026-09-30", "all_day": true})).unwrap();
        assert!(s.contains("set endDate to startDate + (1 * days)") && s.contains("allday event:true") && s.contains("first calendar whose writable is true"));
        let t = script(&json!({"title": "Call", "start": "2026-09-30T10:00"})).unwrap();
        assert!(t.contains("set endDate to startDate + (60 * minutes)"));
        assert_eq!(script(&json!({"start": "2026-09-30T10:00"})).unwrap_err(), "the event has no title");
        assert!(script(&json!({"title": "x"})).is_err());
    }

    #[test]
    fn what_the_script_rejects_is_what_is_asked_for() {
        assert_eq!(CalendarSkill.needed(&json!({"title": "x", "start": "2026-09-30T10:00"})).len(), 0);
        let n = CalendarSkill.needed(&json!({"title": "x"}));
        assert_eq!(n.len(), 1);
        assert_eq!(n[0].field, "start");
        let fields: Vec<String> = CalendarSkill.needed(&json!({"start": "2026-09-30T10:00"})).iter().map(|n| n.field.clone()).collect();
        assert_eq!(fields, vec!["title"]);
        assert!(CalendarSkill.check(&json!({"start": "2026-09-30T10:00"})).is_err());
        assert!(CalendarSkill.check(&json!({"title": "x", "start": "2026-09-30T10:00"})).is_ok());
    }
}
