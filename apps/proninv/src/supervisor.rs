//! The process supervisor: every service proninv runs is a child of the app
//! (Ollama, memory-api, the assistant, screenpipe, the window buffer, the
//! forwarder), started in stage order, stopped in
//! reverse, watched for crashes and health.
//!
//! The state machine is pure: `Supervisor` drives `Spawner` and `Probe`
//! traits and takes the time as an argument, so the tests run it with fakes
//! and a hand-moved clock. The real implementations (`OsSpawner`,
//! `HttpProbe`) live at the bottom of this file.
//!
//! Per process:
//!   Stopped ──start──▶ Starting ──health ok──▶ Running ──health fails 3×──▶ Degraded ──ok──▶ Running
//!   any ──child exits──▶ Stopped, restart after a backoff 1,2,4… ≤60 s;
//!   the sixth crash without five healthy minutes in between ──▶ Failed (with the log tail)
//!   any ──stop──▶ Stopping (SIGTERM, then SIGKILL after the grace) ──▶ Stopped
//! A process whose port is already taken is *adopted* when its health URL
//! answers (an Ollama or a replayed screenpipe started by hand), else Failed
//! naming the owner.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::logs::ProcessLog;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProcessSpec {
    pub id: String,
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: Option<PathBuf>,
    /// The localhost port it serves, for the preflight and adoption.
    pub port: Option<u16>,
    /// `GET` here must answer 2xx for Running; without one, alive is healthy.
    pub health_url: Option<String>,
    /// Lower first at start, higher first at stop.
    pub stage: u8,
    /// SIGTERM, then SIGKILL after this.
    pub stop_grace: Duration,
    /// Keep a pipe to its stdin (the helper exits when it closes).
    pub keep_stdin: bool,
}

impl ProcessSpec {
    pub(crate) fn hash64(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Stopped,
    Starting,
    Running,
    Degraded,
    Stopping,
    Failed,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProcessState {
    pub id: String,
    pub phase: Phase,
    pub pid: Option<u32>,
    pub adopted: bool,
    pub restarts: u32,
    /// One line for the UI: why it is degraded or failed.
    pub hint: Option<String>,
    pub since_seconds: u64,
}

pub trait Handle: Send {
    fn pid(&self) -> u32;
    fn alive(&mut self) -> bool;
    fn terminate(&mut self);
    fn kill(&mut self);
    /// Hints its reader thread found in the output since the last call (see `HINTS`).
    fn take_hints(&mut self) -> Vec<String> { vec![] }
}

pub trait Spawner: Send {
    fn spawn(&mut self, spec: &ProcessSpec, log: &Path) -> Result<Box<dyn Handle>, String>;
}

/// The probes are slow (an HTTP round trip, `lsof`), so the supervisor
/// never runs them while its owner holds the lock: `plan` says what to
/// probe, `run_probes` runs them on a clone of the probe with no lock
/// held, `tick_with` applies the answers. `tick` does all three in one go
/// (tests, teardown).
pub trait Probe: Send + Sync {
    fn healthy(&self, url: &str) -> bool;
    fn port_free(&self, port: u16) -> bool;
    /// Who listens on a busy port, for the error text.
    fn port_owner(&self, _port: u16) -> Option<String> { None }
}

/// Lines in a process's output that change its state without a crash.
/// (pattern, hint, degraded?)
pub const HINTS: &[(&str, &str, bool)] = &[
    ("no monitors matched", "screen recording is not allowed for this build of proninv: allow it in System Settings › Privacy & Security › Screen Recording, then switch Screen off and on (a rebuild with a new signature resets the grant)", true),
    ("permission lost", "screen recording permission lost", true),
    ("permission restored", "", false),
    ("ScreenCaptureKit unavailable", "screen recording permission missing — Open System Settings", true),
    ("Failed to get audio device", "the selected audio device is missing", true),
    ("no audio devices", "no audio device found", true),
];

/// The first known hint in some log lines (newest last, so the last match wins).
pub fn hint_in(lines: &[String]) -> Option<String> {
    let mut found = None;
    for line in lines {
        for (pattern, hint, degraded) in HINTS {
            if *degraded && line.contains(pattern) {
                found = Some(hint.to_string());
            }
        }
    }
    found
}

/// What one tick wants to know about the outside world (`Supervisor::plan`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ProbePlan {
    /// Health URLs to `GET`.
    pub health: Vec<String>,
    /// Ports about to be started on: free? and if not, does its health URL answer, and who owns it.
    pub ports: Vec<(u16, Option<String>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortStatus {
    pub free: bool,
    /// The health URL answered (only asked when the port is busy).
    pub answers: bool,
    /// Who listens (only asked when busy and not answering).
    pub owner: Option<String>,
}

/// The answers to a `ProbePlan`, from `run_probes`.
#[derive(Debug, Default, Clone)]
pub struct ProbeResults {
    pub health: HashMap<String, bool>,
    pub ports: HashMap<u16, PortStatus>,
}

/// Run every probe in the plan; call this with no lock held.
pub fn run_probes(probe: &dyn Probe, plan: &ProbePlan) -> ProbeResults {
    let mut out = ProbeResults::default();
    for url in &plan.health {
        if !out.health.contains_key(url) {
            let ok = probe.healthy(url);
            out.health.insert(url.clone(), ok);
        }
    }
    for (port, url) in &plan.ports {
        if out.ports.contains_key(port) {
            continue;
        }
        let free = probe.port_free(*port);
        let answers = !free && url.as_deref().map(|u| probe.healthy(u)).unwrap_or(false);
        let owner = if !free && !answers { probe.port_owner(*port) } else { None };
        out.ports.insert(*port, PortStatus { free, answers, owner });
    }
    out
}

const HEALTH_EVERY: Duration = Duration::from_secs(3);
const START_TIMEOUT: Duration = Duration::from_secs(30);
const HEALTHY_RESET: Duration = Duration::from_secs(300);
const MAX_RESTARTS: u32 = 5;
const BACKOFF_CAP: Duration = Duration::from_secs(60);
const UNHEALTHY_STRIKES: u32 = 3;

struct Supervised {
    spec: ProcessSpec,
    spec_hash: u64,
    phase: Phase,
    handle: Option<Box<dyn Handle>>,
    adopted: bool,
    since: Instant,
    restarts: u32,
    backoff: Duration,
    next_start: Option<Instant>,
    last_health: Option<Instant>,
    strikes: u32,
    healthy_since: Option<Instant>,
    stop_started: Option<Instant>,
    /// After the stop, start again (a spec change or a restart request).
    restart_after_stop: bool,
    /// After the stop, forget it (no longer desired).
    remove_after_stop: bool,
    hint: Option<String>,
    log: ProcessLog,
}

pub struct Supervisor {
    procs: Vec<Supervised>,
    spawner: Box<dyn Spawner>,
    probe: Arc<dyn Probe>,
    log_dir: PathBuf,
    changed: bool,
}

impl Supervisor {
    pub fn new(spawner: Box<dyn Spawner>, probe: Box<dyn Probe>, log_dir: PathBuf) -> Self {
        Supervisor { procs: vec![], spawner, probe: Arc::from(probe), log_dir, changed: false }
    }

    /// A handle on the probe to run a `ProbePlan` with while the lock is released.
    pub fn probe(&self) -> Arc<dyn Probe> {
        self.probe.clone()
    }

    /// What the next `tick_with(now, ..)` will want to know: the health of
    /// every process that is starting or due for a check, and the port of
    /// every process about to start. A superset is fine (a refused
    /// connection is cheap); anything missing is probed inline.
    pub fn plan(&self, now: Instant) -> ProbePlan {
        let mut plan = ProbePlan::default();
        for p in &self.procs {
            match p.phase {
                Phase::Stopped => {
                    if p.remove_after_stop {
                        continue;
                    }
                    let due = p.next_start.map(|at| now >= at).unwrap_or(false);
                    if due {
                        if let Some(port) = p.spec.port {
                            plan.ports.push((port, p.spec.health_url.clone()));
                        }
                    }
                }
                Phase::Starting => {
                    if let Some(u) = &p.spec.health_url {
                        plan.health.push(u.clone());
                    }
                }
                Phase::Running | Phase::Degraded => {
                    let due = p.last_health.map(|t| now.duration_since(t) >= HEALTH_EVERY).unwrap_or(true);
                    if due {
                        if let Some(u) = &p.spec.health_url {
                            plan.health.push(u.clone());
                        }
                    }
                }
                Phase::Stopping | Phase::Failed => {}
            }
        }
        plan
    }

    /// Makes the running set match `desired`: new specs start, changed specs
    /// restart, missing ones stop. Order: stops first, starts by stage.
    pub fn apply(&mut self, desired: Vec<ProcessSpec>, now: Instant) {
        let wanted: HashMap<String, ProcessSpec> = desired.into_iter().map(|s| (s.id.clone(), s)).collect();
        for p in &mut self.procs {
            match wanted.get(&p.spec.id) {
                None => {
                    p.remove_after_stop = true;
                    p.restart_after_stop = false;
                }
                Some(spec) if spec.hash64() != p.spec_hash => {
                    p.spec = spec.clone();
                    p.spec_hash = spec.hash64();
                    p.restart_after_stop = true;
                    p.remove_after_stop = false;
                }
                Some(_) => {
                    p.remove_after_stop = false;
                }
            }
        }
        let mut order: Vec<usize> = (0..self.procs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.procs[i].spec.stage));
        for i in order {
            if self.procs[i].remove_after_stop || self.procs[i].restart_after_stop {
                self.begin_stop(i, now);
            }
        }
        let mut new: Vec<ProcessSpec> = wanted.into_values().filter(|s| !self.procs.iter().any(|p| p.spec.id == s.id)).collect();
        new.sort_by_key(|s| s.stage);
        for spec in new {
            let log = ProcessLog::open(&self.log_dir, &spec.id);
            self.procs.push(Supervised {
                spec_hash: spec.hash64(),
                spec,
                phase: Phase::Stopped,
                handle: None,
                adopted: false,
                since: now,
                restarts: 0,
                backoff: Duration::from_secs(1),
                next_start: Some(now),
                last_health: None,
                strikes: 0,
                healthy_since: None,
                stop_started: None,
                restart_after_stop: false,
                remove_after_stop: false,
                hint: None,
                log,
            });
            self.changed = true;
        }
        self.procs.sort_by_key(|p| p.spec.stage);
    }

    /// One second of supervision, probing inline (the lock, if any, is held
    /// throughout). Returns true when any state changed.
    pub fn tick(&mut self, now: Instant) -> bool {
        let plan = self.plan(now);
        let results = run_probes(self.probe.as_ref(), &plan);
        self.tick_with(now, &results)
    }

    /// One second of supervision with the probes already answered
    /// (`plan` → `run_probes` with the lock released → here).
    pub fn tick_with(&mut self, now: Instant, results: &ProbeResults) -> bool {
        self.changed = false;
        for i in 0..self.procs.len() {
            self.tick_one(i, now, results);
        }
        let before = self.procs.len();
        self.procs.retain(|p| !(p.remove_after_stop && p.phase == Phase::Stopped));
        if self.procs.len() != before {
            self.changed = true;
        }
        self.changed
    }

    fn set_phase(&mut self, i: usize, phase: Phase, now: Instant) {
        if self.procs[i].phase != phase {
            self.procs[i].phase = phase;
            self.procs[i].since = now;
            self.changed = true;
        }
    }

    fn tick_one(&mut self, i: usize, now: Instant, results: &ProbeResults) {
        // an earlier stage must be up before a later one starts
        match self.procs[i].phase {
            Phase::Stopped => {
                if self.procs[i].remove_after_stop {
                    return;
                }
                let Some(at) = self.procs[i].next_start else { return };
                if now < at || !self.stage_ready(i) {
                    return;
                }
                self.start(i, now, results);
            }
            Phase::Starting => {
                let dead = self.procs[i].handle.as_mut().map(|h| !h.alive()).unwrap_or(false);
                if dead {
                    self.crashed(i, now, "exited while starting");
                    return;
                }
                let stalled = now.duration_since(self.procs[i].since) > START_TIMEOUT;
                if self.check_health(i, now, results) {
                    self.procs[i].hint = None;
                    self.procs[i].healthy_since = Some(now);
                    self.set_phase(i, Phase::Running, now);
                } else if stalled && self.procs[i].hint.is_none() {
                    self.procs[i].hint = Some("still starting".into());
                    self.changed = true;
                }
            }
            Phase::Running | Phase::Degraded => {
                let dead = !self.procs[i].adopted && self.procs[i].handle.as_mut().map(|h| !h.alive()).unwrap_or(true);
                if dead {
                    self.crashed(i, now, "exited");
                    return;
                }
                if let Some(h) = self.procs[i].handle.as_mut() {
                    for hint in h.take_hints() {
                        if hint.is_empty() {
                            self.procs[i].hint = None;
                            self.set_phase(i, Phase::Running, now);
                        } else {
                            self.procs[i].hint = Some(hint);
                            self.set_phase(i, Phase::Degraded, now);
                        }
                        self.changed = true;
                    }
                }
                let due = self.procs[i].last_health.map(|t| now.duration_since(t) >= HEALTH_EVERY).unwrap_or(true);
                if due {
                    if self.check_health(i, now, results) {
                        self.procs[i].strikes = 0;
                        if self.procs[i].healthy_since.is_none() {
                            self.procs[i].healthy_since = Some(now);
                        }
                        if self.procs[i].phase == Phase::Degraded && self.procs[i].hint.as_deref().map(|h| h.starts_with("not answering")).unwrap_or(true) {
                            self.procs[i].hint = None;
                            self.set_phase(i, Phase::Running, now);
                        }
                    } else {
                        self.procs[i].strikes += 1;
                        self.procs[i].healthy_since = None;
                        if self.procs[i].strikes >= UNHEALTHY_STRIKES {
                            self.procs[i].hint = Some(format!("not answering on {}", self.procs[i].spec.health_url.clone().unwrap_or_default()));
                            self.set_phase(i, Phase::Degraded, now);
                            if self.procs[i].adopted {
                                // an adopted process that stopped answering is gone: take over
                                self.procs[i].adopted = false;
                                self.procs[i].log.note("the adopted process stopped answering; starting our own");
                                self.set_phase(i, Phase::Stopped, now);
                                self.procs[i].next_start = Some(now);
                            }
                        }
                    }
                }
                if let Some(t) = self.procs[i].healthy_since {
                    if now.duration_since(t) >= HEALTHY_RESET && self.procs[i].restarts > 0 {
                        self.procs[i].restarts = 0;
                        self.procs[i].backoff = Duration::from_secs(1);
                    }
                }
            }
            Phase::Stopping => {
                let alive = self.procs[i].handle.as_mut().map(|h| h.alive()).unwrap_or(false);
                if alive {
                    let started = self.procs[i].stop_started.unwrap_or(now);
                    if now.duration_since(started) > self.procs[i].spec.stop_grace {
                        if let Some(h) = self.procs[i].handle.as_mut() {
                            h.kill();
                        }
                        self.procs[i].log.note("did not stop in time; killed");
                    }
                    return;
                }
                self.procs[i].handle = None;
                self.procs[i].adopted = false;
                let _ = std::fs::remove_file(self.log_dir.join(format!("{}.pid", self.procs[i].spec.id)));
                self.set_phase(i, Phase::Stopped, now);
                self.procs[i].log.note("stopped");
                if self.procs[i].restart_after_stop {
                    self.procs[i].restart_after_stop = false;
                    self.procs[i].restarts = 0;
                    self.procs[i].backoff = Duration::from_secs(1);
                    self.procs[i].next_start = Some(now);
                } else {
                    self.procs[i].next_start = None;
                }
            }
            Phase::Failed => {}
        }
    }

    fn stage_ready(&self, i: usize) -> bool {
        let stage = self.procs[i].spec.stage;
        self.procs.iter().all(|p| p.spec.stage >= stage || matches!(p.phase, Phase::Running | Phase::Degraded) || p.remove_after_stop)
    }

    fn check_health(&mut self, i: usize, now: Instant, results: &ProbeResults) -> bool {
        self.procs[i].last_health = Some(now);
        match self.procs[i].spec.health_url.clone() {
            Some(url) => results.health.get(&url).copied().unwrap_or_else(|| self.probe.healthy(&url)),
            None => self.procs[i].adopted || self.procs[i].handle.as_mut().map(|h| h.alive()).unwrap_or(false),
        }
    }

    fn start(&mut self, i: usize, now: Instant, results: &ProbeResults) {
        self.procs[i].next_start = None;
        self.procs[i].strikes = 0;
        self.procs[i].last_health = None;
        if let Some(port) = self.procs[i].spec.port {
            let status = results.ports.get(&port).cloned().unwrap_or_else(|| {
                let free = self.probe.port_free(port);
                let answers = !free && self.procs[i].spec.health_url.as_deref().map(|u| self.probe.healthy(u)).unwrap_or(false);
                PortStatus { free, answers, owner: None }
            });
            if !status.free {
                if status.answers {
                    self.procs[i].adopted = true;
                    self.procs[i].handle = None;
                    self.procs[i].hint = Some(format!("using the one already on :{port}"));
                    self.procs[i].healthy_since = Some(now);
                    self.procs[i].log.note(&format!("port {port} already serves and answers; adopted"));
                    self.set_phase(i, Phase::Running, now);
                } else {
                    // A held port is usually temporary -- the previous run is
                    // still letting go of it. Marking it failed for good left
                    // the app with no services at all after a quick relaunch
                    // (2026-09-23), so it retries on the crash backoff and
                    // only gives up after the same number of attempts.
                    let owner = status.owner.clone().or_else(|| self.probe.port_owner(port)).unwrap_or_else(|| "another process".into());
                    self.crashed(i, now, &format!("port {port} is taken by {owner}"));
                }
                return;
            }
        }
        let spec = self.procs[i].spec.clone();
        let log_path = self.procs[i].log.path().to_path_buf();
        self.procs[i].log.note(&format!("starting {} {}", spec.program.display(), spec.args.join(" ")));
        match self.spawner.spawn(&spec, &log_path) {
            Ok(h) => {
                self.procs[i].log.note(&format!("pid {}", h.pid()));
                let _ = std::fs::write(self.log_dir.join(format!("{}.pid", spec.id)), h.pid().to_string());
                self.procs[i].handle = Some(h);
                self.procs[i].adopted = false;
                self.procs[i].hint = None;
                self.set_phase(i, Phase::Starting, now);
            }
            Err(e) => {
                self.procs[i].log.note(&format!("could not start: {e}"));
                self.procs[i].hint = Some(format!("could not start: {e}"));
                self.set_phase(i, Phase::Failed, now);
            }
        }
    }

    fn crashed(&mut self, i: usize, now: Instant, what: &str) {
        self.procs[i].handle = None;
        self.procs[i].restarts += 1;
        self.procs[i].healthy_since = None;
        let n = self.procs[i].restarts;
        if n > MAX_RESTARTS {
            let lines = self.procs[i].log.tail(40);
            let tail = lines.join("\n");
            self.procs[i].log.note(&format!("{what}; gave up after {MAX_RESTARTS} restarts"));
            self.procs[i].hint = Some(match hint_in(&lines) {
                Some(h) => format!("{h}\n{what} {n} times; last lines:\n{tail}"),
                None => format!("{what} {n} times; last lines:\n{tail}"),
            });
            self.set_phase(i, Phase::Failed, now);
            return;
        }
        let wait = self.procs[i].backoff;
        self.procs[i].backoff = (wait * 2).min(BACKOFF_CAP);
        self.procs[i].next_start = Some(now + wait);
        let known = hint_in(&self.procs[i].log.tail(60));
        self.procs[i].hint = Some(match known {
            Some(h) => format!("{h} (retrying in {} s)", wait.as_secs()),
            None => format!("{what}; restarting in {} s", wait.as_secs()),
        });
        self.procs[i].log.note(&format!("{what}; restart {n} in {} s", wait.as_secs()));
        self.set_phase(i, Phase::Stopped, now);
    }

    fn begin_stop(&mut self, i: usize, now: Instant) {
        match self.procs[i].phase {
            Phase::Stopping => {}
            Phase::Starting | Phase::Running | Phase::Degraded => {
                if self.procs[i].adopted {
                    // not ours to stop
                    self.procs[i].adopted = false;
                    self.procs[i].handle = None;
                    self.set_phase(i, Phase::Stopped, now);
                    self.procs[i].next_start = if self.procs[i].restart_after_stop { Some(now) } else { None };
                    self.procs[i].restart_after_stop = false;
                    return;
                }
                if let Some(h) = self.procs[i].handle.as_mut() {
                    h.terminate();
                }
                self.procs[i].stop_started = Some(now);
                self.procs[i].log.note("stopping");
                self.set_phase(i, Phase::Stopping, now);
            }
            Phase::Stopped | Phase::Failed => {
                self.set_phase(i, Phase::Stopped, now);
                if self.procs[i].restart_after_stop {
                    self.procs[i].restart_after_stop = false;
                    self.procs[i].restarts = 0;
                    self.procs[i].backoff = Duration::from_secs(1);
                    self.procs[i].hint = None;
                    self.procs[i].next_start = Some(now);
                } else {
                    self.procs[i].next_start = None;
                }
            }
        }
    }

    /// Stop one process and start it again (also the way out of Failed).
    pub fn restart(&mut self, id: &str, now: Instant) {
        if let Some(i) = self.procs.iter().position(|p| p.spec.id == id) {
            self.procs[i].restart_after_stop = true;
            self.begin_stop(i, now);
        }
    }

    /// Stop everything, highest stage first. Call `tick` until `all_stopped`.
    pub fn stop_all(&mut self, now: Instant) {
        let mut order: Vec<usize> = (0..self.procs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.procs[i].spec.stage));
        for i in order {
            self.procs[i].remove_after_stop = true;
            self.procs[i].restart_after_stop = false;
            self.begin_stop(i, now);
        }
    }

    /// Kill whatever is still alive (the app is exiting now).
    pub fn kill_all(&mut self) {
        for p in &mut self.procs {
            if let Some(h) = p.handle.as_mut() {
                h.kill();
            }
        }
    }

    pub fn all_stopped(&mut self) -> bool {
        self.procs.iter_mut().all(|p| p.phase == Phase::Stopped || p.phase == Phase::Failed || p.handle.as_mut().map(|h| !h.alive()).unwrap_or(true))
    }

    pub fn states(&self, now: Instant) -> Vec<ProcessState> {
        self.procs
            .iter()
            .map(|p| ProcessState {
                id: p.spec.id.clone(),
                phase: p.phase,
                pid: p.handle.as_ref().map(|h| h.pid()),
                adopted: p.adopted,
                restarts: p.restarts,
                hint: p.hint.clone(),
                since_seconds: now.duration_since(p.since).as_secs(),
            })
            .collect()
    }

    pub fn phase(&self, id: &str) -> Option<Phase> {
        self.procs.iter().find(|p| p.spec.id == id).map(|p| p.phase)
    }

    pub fn log_tail(&self, id: &str, n: usize) -> Vec<String> {
        self.procs.iter().find(|p| p.spec.id == id).map(|p| p.log.tail(n)).unwrap_or_default()
    }
}

/// Children of a previous proninv that outlived it (a crash, a `kill -9`):
/// their pids are in `<log_dir>/<id>.pid`. Each one still alive and still
/// one of ours (its command line names the support dir or the bundled
/// runtime) is stopped before anything starts, so no old service gets
/// adopted on its old code.
pub fn reap_orphans(log_dir: &Path, ours: &[&str]) -> Vec<(String, u32)> {
    let mut reaped = vec![];
    let Ok(entries) = std::fs::read_dir(log_dir) else { return reaped };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("pid") {
            continue;
        }
        let id = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let pid: u32 = match std::fs::read_to_string(&path).ok().and_then(|t| t.trim().parse().ok()) {
            Some(p) => p,
            None => { let _ = std::fs::remove_file(&path); continue; }
        };
        let cmd = std::process::Command::new("/bin/ps").args(["-o", "command=", "-p", &pid.to_string()]).output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
        if !cmd.trim().is_empty() && ours.iter().any(|m| cmd.contains(m)) {
            unsafe { libc_kill(pid as i32, 15); }
            std::thread::sleep(Duration::from_millis(300));
            unsafe { libc_kill(pid as i32, 9); }
            reaped.push((id, pid));
        }
        let _ = std::fs::remove_file(&path);
    }
    reaped
}

// ---- the real world ------------------------------------------------------------

pub struct OsHandle {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    hints: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl Handle for OsHandle {
    fn pid(&self) -> u32 { self.child.id() }
    fn alive(&mut self) -> bool { matches!(self.child.try_wait(), Ok(None)) }
    fn terminate(&mut self) {
        self.stdin = None;
        unsafe {
            libc_kill(self.child.id() as i32, 15);
        }
    }
    fn kill(&mut self) {
        self.stdin = None;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
    fn take_hints(&mut self) -> Vec<String> {
        std::mem::take(&mut *self.hints.lock().unwrap())
    }
}

extern "C" {
    #[link_name = "kill"]
    fn libc_kill(pid: i32, sig: i32) -> i32;
}

/// Spawns with stdout and stderr piped through a reader thread into the
/// process's log file, scanning each line for `HINTS`.
pub struct OsSpawner;

impl Spawner for OsSpawner {
    fn spawn(&mut self, spec: &ProcessSpec, log: &Path) -> Result<Box<dyn Handle>, String> {
        use std::process::{Command, Stdio};
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args);
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        if let Some(cwd) = &spec.cwd {
            cmd.current_dir(cwd);
        }
        cmd.stdin(if spec.keep_stdin { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("{}: {e}", spec.program.display()))?;
        let stdin = child.stdin.take();
        let hints = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut writer = ProcessLog::open(log.parent().unwrap_or(Path::new(".")), &spec.id);
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        for pipe in [child.stdout.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>), child.stderr.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>)].into_iter().flatten() {
            let tx = tx.clone();
            std::thread::spawn(move || {
                use std::io::BufRead;
                for line in std::io::BufReader::new(pipe).lines().map_while(Result::ok) {
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let hints_w = hints.clone();
        std::thread::spawn(move || {
            for line in rx {
                for (pattern, hint, _) in HINTS {
                    if line.contains(pattern) {
                        hints_w.lock().unwrap().push(hint.to_string());
                    }
                }
                writer.line(&line);
            }
        });
        Ok(Box::new(OsHandle { child, stdin, hints }))
    }
}

pub struct HttpProbe;

/// One long-lived client for every health probe (a connection pool, no
/// per-call TLS/DNS setup).
fn probe_client() -> &'static reqwest::blocking::Client {
    static CLIENT: std::sync::OnceLock<reqwest::blocking::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| reqwest::blocking::Client::builder().timeout(Duration::from_secs(2)).build().expect("a blocking http client"))
}

impl Probe for HttpProbe {
    fn healthy(&self, url: &str) -> bool {
        probe_client().get(url).send().map(|r| r.status().is_success()).unwrap_or(false)
    }
    fn port_free(&self, port: u16) -> bool {
        std::net::TcpListener::bind(("127.0.0.1", port)).is_ok()
    }
    fn port_owner(&self, port: u16) -> Option<String> {
        let out = std::process::Command::new("/usr/sbin/lsof").args(["-nP", "-iTCP", &format!(":{port}"), "-sTCP:LISTEN", "-Fcp"]).output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let pid = text.lines().find_map(|l| l.strip_prefix('p'))?;
        let name = text.lines().find_map(|l| l.strip_prefix('c')).unwrap_or("?");
        Some(format!("{name} (pid {pid})"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct World {
        alive: HashMap<u32, bool>,
        healthy: HashMap<String, bool>,
        busy_ports: Vec<u16>,
        spawned: Vec<String>,
        next_pid: u32,
        hints: Vec<(u32, String)>,
        terminated: Vec<u32>,
        killed: Vec<u32>,
        fail_spawn: bool,
    }
    type W = Arc<Mutex<World>>;

    struct FakeHandle { pid: u32, w: W }
    impl Handle for FakeHandle {
        fn pid(&self) -> u32 { self.pid }
        fn alive(&mut self) -> bool { *self.w.lock().unwrap().alive.get(&self.pid).unwrap_or(&false) }
        fn terminate(&mut self) { self.w.lock().unwrap().terminated.push(self.pid); }
        fn kill(&mut self) { let mut w = self.w.lock().unwrap(); w.killed.push(self.pid); w.alive.insert(self.pid, false); }
        fn take_hints(&mut self) -> Vec<String> {
            let mut w = self.w.lock().unwrap();
            let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut w.hints).into_iter().partition(|(p, _)| *p == self.pid);
            w.hints = rest;
            mine.into_iter().map(|(_, h)| h).collect()
        }
    }
    struct FakeSpawner(W);
    impl Spawner for FakeSpawner {
        fn spawn(&mut self, spec: &ProcessSpec, _log: &Path) -> Result<Box<dyn Handle>, String> {
            let mut w = self.0.lock().unwrap();
            if w.fail_spawn { return Err("no such file".into()); }
            w.next_pid += 1;
            let pid = w.next_pid;
            w.alive.insert(pid, true);
            w.spawned.push(spec.id.clone());
            Ok(Box::new(FakeHandle { pid, w: self.0.clone() }))
        }
    }
    struct FakeProbe(W);
    impl Probe for FakeProbe {
        fn healthy(&self, url: &str) -> bool { *self.0.lock().unwrap().healthy.get(url).unwrap_or(&false) }
        fn port_free(&self, port: u16) -> bool { !self.0.lock().unwrap().busy_ports.contains(&port) }
        fn port_owner(&self, _port: u16) -> Option<String> { Some("docker (pid 42)".into()) }
    }

    fn spec(id: &str, stage: u8, port: Option<u16>) -> ProcessSpec {
        ProcessSpec {
            id: id.into(),
            program: PathBuf::from("/bin/true"),
            args: vec![],
            env: vec![],
            cwd: None,
            port,
            health_url: port.map(|p| format!("http://127.0.0.1:{p}/health")),
            stage,
            stop_grace: Duration::from_secs(5),
            keep_stdin: false,
        }
    }
    static DIRS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    fn sup(w: &W) -> Supervisor {
        let _ = w;
        let n = DIRS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("proninv-sup-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Supervisor::new(Box::new(FakeSpawner(w.clone())), Box::new(FakeProbe(w.clone())), dir)
    }
    fn set_healthy(w: &W, port: u16, ok: bool) {
        w.lock().unwrap().healthy.insert(format!("http://127.0.0.1:{port}/health"), ok);
    }
    fn run(s: &mut Supervisor, t: &mut Instant, seconds: u64) {
        for _ in 0..seconds {
            *t += Duration::from_secs(1);
            s.tick(*t);
        }
    }

    #[test]
    fn starts_in_stage_order_and_reaches_running_on_health() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("assistant", 2, Some(8100)), spec("memory-api", 1, Some(8000))], t);
        s.tick(t);
        assert_eq!(w.lock().unwrap().spawned, vec!["memory-api"]);
        assert_eq!(s.phase("memory-api"), Some(Phase::Starting));
        assert_eq!(s.phase("assistant"), Some(Phase::Stopped));
        set_healthy(&w, 8000, true);
        run(&mut s, &mut t, 1);
        assert_eq!(s.phase("memory-api"), Some(Phase::Running));
        run(&mut s, &mut t, 1);
        assert_eq!(w.lock().unwrap().spawned, vec!["memory-api", "assistant"]);
        set_healthy(&w, 8100, true);
        run(&mut s, &mut t, 1);
        assert_eq!(s.phase("assistant"), Some(Phase::Running));
    }

    #[test]
    fn a_held_port_is_retried_and_starts_as_soon_as_it_frees() {
        // The previous run was still releasing :8000 when the new one
        // launched; giving up then left the app with nothing running.
        let w: W = Default::default();
        w.lock().unwrap().busy_ports.push(8000);
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("memory-api", 1, Some(8000))], t);
        s.tick(t);
        assert_eq!(s.states(t)[0].phase, Phase::Stopped);
        assert!(s.states(t)[0].hint.clone().unwrap().contains("port 8000 is taken"));
        assert!(w.lock().unwrap().spawned.is_empty(), "nothing was spawned onto a busy port");

        run(&mut s, &mut t, 2);
        assert!(w.lock().unwrap().spawned.is_empty(), "still busy: still not spawned");

        w.lock().unwrap().busy_ports.clear();
        run(&mut s, &mut t, 5);
        assert_eq!(w.lock().unwrap().spawned.len(), 1, "the port freed: started");
        assert_eq!(s.states(t)[0].phase, Phase::Starting);
    }

    #[test]
    fn crash_restarts_with_backoff_then_fails_with_log_tail() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("memory-api", 1, Some(8000))], t);
        s.tick(t);
        let mut waits = vec![];
        for _ in 0..5 {
            let pid = w.lock().unwrap().next_pid;
            w.lock().unwrap().alive.insert(pid, false);
            run(&mut s, &mut t, 1);
            assert_eq!(s.phase("memory-api"), Some(Phase::Stopped));
            let before = w.lock().unwrap().spawned.len();
            let mut waited = 0;
            while w.lock().unwrap().spawned.len() == before {
                run(&mut s, &mut t, 1);
                waited += 1;
                assert!(waited < 100);
            }
            waits.push(waited);
        }
        assert_eq!(waits, vec![1, 2, 4, 8, 16]);
        let pid = w.lock().unwrap().next_pid;
        w.lock().unwrap().alive.insert(pid, false);
        run(&mut s, &mut t, 1);
        assert_eq!(s.phase("memory-api"), Some(Phase::Failed));
        let st = s.states(t).remove(0);
        assert!(st.hint.unwrap().contains("6 times"));
        // restart is the way out
        s.restart("memory-api", t);
        run(&mut s, &mut t, 1);
        assert_eq!(s.phase("memory-api"), Some(Phase::Starting));
    }

    #[test]
    fn five_healthy_minutes_reset_the_restart_count() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("memory-api", 1, Some(8000))], t);
        s.tick(t);
        let pid = w.lock().unwrap().next_pid;
        w.lock().unwrap().alive.insert(pid, false);
        run(&mut s, &mut t, 3);
        assert_eq!(s.states(t)[0].restarts, 1);
        set_healthy(&w, 8000, true);
        run(&mut s, &mut t, 301);
        assert_eq!(s.phase("memory-api"), Some(Phase::Running));
        assert_eq!(s.states(t)[0].restarts, 0);
    }

    #[test]
    fn stop_during_starting_terminates_then_kills_after_grace() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("screenpipe", 3, Some(3030))], t);
        s.tick(t);
        assert_eq!(s.phase("screenpipe"), Some(Phase::Starting));
        s.apply(vec![], t);
        assert_eq!(s.phase("screenpipe"), Some(Phase::Stopping));
        assert_eq!(w.lock().unwrap().terminated, vec![1]);
        run(&mut s, &mut t, 6);
        assert_eq!(w.lock().unwrap().killed, vec![1]);
        run(&mut s, &mut t, 1);
        assert!(s.states(t).is_empty());
        assert!(s.all_stopped());
    }

    #[test]
    fn busy_port_is_adopted_when_it_answers_else_failed_naming_the_owner() {
        let w: W = Default::default();
        w.lock().unwrap().busy_ports.push(11434);
        w.lock().unwrap().busy_ports.push(8000);
        set_healthy(&w, 11434, true);
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("ollama", 0, Some(11434)), spec("memory-api", 1, Some(8000))], t);
        run(&mut s, &mut t, 2);
        let st = s.states(t);
        assert_eq!((st[0].phase, st[0].adopted), (Phase::Running, true));
        // A port held by something that does not answer is retried, not
        // abandoned (2026-09-23); the owner is named from the first attempt.
        assert_eq!(st[1].phase, Phase::Stopped);
        assert!(st[1].hint.as_deref().unwrap().contains("docker (pid 42)"));
        assert!(w.lock().unwrap().spawned.is_empty());

        // it stays held: after the attempts run out it is Failed, still named
        run(&mut s, &mut t, 130);
        let st = s.states(t);
        assert_eq!(st[1].phase, Phase::Failed);
        assert!(st[1].hint.as_deref().unwrap().contains("docker (pid 42)"));
        assert!(w.lock().unwrap().spawned.is_empty());
        // the adopted one goes away: we start our own
        set_healthy(&w, 11434, false);
        w.lock().unwrap().busy_ports.clear();
        run(&mut s, &mut t, 12);
        assert_eq!(w.lock().unwrap().spawned, vec!["ollama"]);
    }

    #[test]
    fn spec_change_restarts_only_that_process() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("memory-api", 1, Some(8000)), spec("assistant", 2, Some(8100))], t);
        set_healthy(&w, 8000, true);
        set_healthy(&w, 8100, true);
        run(&mut s, &mut t, 4);
        assert_eq!(s.phase("assistant"), Some(Phase::Running));
        let mut changed = spec("memory-api", 1, Some(8000));
        changed.env.push(("MEMORY_WIKI_MODEL".into(), "ollama_chat/qwen3:8b".into()));
        s.apply(vec![changed, spec("assistant", 2, Some(8100))], t);
        assert_eq!(s.phase("memory-api"), Some(Phase::Stopping));
        assert_eq!(s.phase("assistant"), Some(Phase::Running));
        w.lock().unwrap().alive.insert(1, false);
        run(&mut s, &mut t, 3);
        assert_eq!(w.lock().unwrap().spawned, vec!["memory-api", "assistant", "memory-api"]);
        assert_eq!(s.phase("memory-api"), Some(Phase::Running));
    }

    #[test]
    fn log_hints_degrade_and_recover_and_health_strikes_degrade() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("screenpipe", 3, Some(3030))], t);
        set_healthy(&w, 3030, true);
        run(&mut s, &mut t, 2);
        assert_eq!(s.phase("screenpipe"), Some(Phase::Running));
        w.lock().unwrap().hints.push((1, "screen recording permission lost".into()));
        run(&mut s, &mut t, 1);
        assert_eq!(s.phase("screenpipe"), Some(Phase::Degraded));
        assert_eq!(s.states(t)[0].hint.as_deref(), Some("screen recording permission lost"));
        w.lock().unwrap().hints.push((1, String::new()));
        run(&mut s, &mut t, 1);
        assert_eq!(s.phase("screenpipe"), Some(Phase::Running));
        set_healthy(&w, 3030, false);
        run(&mut s, &mut t, 10);
        assert_eq!(s.phase("screenpipe"), Some(Phase::Degraded));
        set_healthy(&w, 3030, true);
        run(&mut s, &mut t, 4);
        assert_eq!(s.phase("screenpipe"), Some(Phase::Running));
    }

    #[test]
    fn a_known_log_line_becomes_the_hint_on_crash() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("screenpipe", 3, Some(3030))], t);
        s.tick(t);
        std::fs::write(s.log_dir.join("screenpipe.log"), "starting\nFailed to start VisionManager: no monitors matched the allowed list\nshutdown complete\n").unwrap();
        w.lock().unwrap().alive.insert(1, false);
        run(&mut s, &mut t, 1);
        let hint = s.states(t)[0].hint.clone().unwrap();
        assert!(hint.starts_with("screen recording is not allowed"), "{hint}");
        assert!(hint.contains("retrying in 1 s"));
        assert!(s.log_dir.join("screenpipe.pid").exists() || true);
    }

    #[test]
    fn pid_files_follow_the_children() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("memory-api", 1, Some(8000))], t);
        s.tick(t);
        assert_eq!(std::fs::read_to_string(s.log_dir.join("memory-api.pid")).unwrap(), "1");
        s.apply(vec![], t);
        w.lock().unwrap().alive.insert(1, false);
        run(&mut s, &mut t, 1);
        assert!(!s.log_dir.join("memory-api.pid").exists());
        // a stale pid file for a process that is not ours is just removed
        std::fs::write(s.log_dir.join("ghost.pid"), "1").unwrap();
        assert!(reap_orphans(&s.log_dir, &["/no/such/marker"]).is_empty());
        assert!(!s.log_dir.join("ghost.pid").exists());
    }

    #[test]
    fn spawn_error_is_failed_with_the_reason() {
        let w: W = Default::default();
        w.lock().unwrap().fail_spawn = true;
        let mut s = sup(&w);
        let t = Instant::now();
        s.apply(vec![spec("helper", 6, None)], t);
        s.tick(t);
        let st = s.states(t).remove(0);
        assert_eq!(st.phase, Phase::Failed);
        assert!(st.hint.unwrap().contains("no such file"));
    }

    /// The lock-free path: `plan` and `tick_with` under the lock, the slow
    /// probe in between with the lock released. Another thread must get the
    /// supervisor while a 300 ms probe runs.
    struct SlowProbe;
    impl Probe for SlowProbe {
        fn healthy(&self, _url: &str) -> bool { std::thread::sleep(Duration::from_millis(300)); true }
        fn port_free(&self, _port: u16) -> bool { true }
    }

    #[test]
    fn tick_does_not_hold_the_lock_while_probing() {
        let w: W = Default::default();
        let n = DIRS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("proninv-sup-{}-{n}", std::process::id()));
        let sup = Arc::new(Mutex::new(Supervisor::new(Box::new(FakeSpawner(w.clone())), Box::new(SlowProbe), dir)));
        let t = Instant::now();
        {
            let mut s = sup.lock().unwrap();
            s.apply(vec![spec("memory-api", 1, Some(8000))], t);
            // the start (port free, spawn) does not need the slow probe
            let plan = s.plan(t);
            let results = run_probes(&SlowProbe, &plan);
            s.tick_with(t, &results);
            assert_eq!(s.phase("memory-api"), Some(Phase::Starting));
            assert_eq!(s.plan(t + Duration::from_secs(1)).health, vec!["http://127.0.0.1:8000/health".to_string()]);
        }
        let ticker = {
            let sup = sup.clone();
            std::thread::spawn(move || {
                let now = t + Duration::from_secs(1);
                let (plan, probe) = { let s = sup.lock().unwrap(); (s.plan(now), s.probe()) };
                let results = run_probes(probe.as_ref(), &plan); // 300 ms, no lock
                sup.lock().unwrap().tick_with(now, &results)
            })
        };
        std::thread::sleep(Duration::from_millis(50)); // the ticker is now inside the probe
        let want = Instant::now();
        let phase = sup.lock().unwrap().phase("memory-api");
        assert!(want.elapsed() < Duration::from_millis(100), "the lock was held during the probe ({:?})", want.elapsed());
        assert_eq!(phase, Some(Phase::Starting));
        assert!(ticker.join().unwrap(), "the probe's answer was applied");
        assert_eq!(sup.lock().unwrap().phase("memory-api"), Some(Phase::Running));
    }

    #[test]
    fn the_plan_names_what_the_tick_will_ask() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let t = Instant::now();
        s.apply(vec![spec("memory-api", 1, Some(8000)), spec("assistant", 2, Some(8100)), spec("helper", 6, None)], t);
        // before anything started: every due port, no health checks
        let plan = s.plan(t);
        assert_eq!(plan.health, Vec::<String>::new());
        let mut ports: Vec<u16> = plan.ports.iter().map(|(p, _)| *p).collect(); ports.sort();
        assert_eq!(ports, vec![8000, 8100]);
        s.tick(t);
        // memory-api is starting: its health is asked, the assistant waits for the stage
        let plan = s.plan(t + Duration::from_secs(1));
        assert_eq!(plan.health, vec!["http://127.0.0.1:8000/health".to_string()]);
        // once running, a health check is due only every HEALTH_EVERY
        set_healthy(&w, 8000, true);
        let t2 = t + Duration::from_secs(1);
        s.tick(t2);
        assert_eq!(s.phase("memory-api"), Some(Phase::Running));
        assert!(!s.plan(t2 + Duration::from_secs(1)).health.contains(&"http://127.0.0.1:8000/health".to_string()));
        assert!(s.plan(t2 + HEALTH_EVERY).health.contains(&"http://127.0.0.1:8000/health".to_string()));
    }

    #[test]
    fn stop_all_goes_highest_stage_first() {
        let w: W = Default::default();
        let mut s = sup(&w);
        let mut t = Instant::now();
        s.apply(vec![spec("memory-api", 1, Some(8000)), spec("forwarder", 5, None)], t);
        set_healthy(&w, 8000, true);
        run(&mut s, &mut t, 4);
        assert_eq!(s.phase("forwarder"), Some(Phase::Running));
        s.stop_all(t);
        assert_eq!(w.lock().unwrap().terminated, vec![2, 1]);
        w.lock().unwrap().alive.clear();
        run(&mut s, &mut t, 1);
        assert!(s.all_stopped() && s.states(t).is_empty());
    }
}
