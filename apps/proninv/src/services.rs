//! What should be running, given the settings: a pure function from
//! `Settings` + credentials + the resolved paths to the list of
//! `ProcessSpec`s the supervisor keeps alive. The env of each process
//! reproduces the lecture compose overlay (`services/docker-compose.run.yml`,
//! `docker-compose.demo.yml`, `docker-compose.lecture.yml`) with the
//! localhost ports in place of container names.
//!
//! | id | when |
//! |---|---|
//! | ollama | a local model is selected (writer or press) |
//! | memory-api, assistant | always |
//! | screenpipe, window-buffer, ingest-forwarder | any capture switch on |
//!
//! Writing off does not stop the forwarder: turns must still reach
//! memory-api for a live press; memory-api itself skips the episodes. That
//! switch is not in the env (a changed env restarts the process): the app
//! posts it to memory-api's `/writing` whenever it comes up or the switch
//! flips.

use std::path::PathBuf;
use std::time::Duration;

use crate::settings::{is_local, Settings};
use crate::supervisor::ProcessSpec;

pub const PORT_OLLAMA: u16 = 11434;
pub const PORT_MEMORY_API: u16 = 8000;
pub const PORT_ASSISTANT: u16 = 8100;
pub const PORT_SCREENPIPE: u16 = 3030;

/// Everything `desired` needs from the machine: resolved by `paths.rs` and
/// the helper at runtime, handed in here so this stays testable.
#[derive(Clone, Debug, Default)]
pub struct Runtime {
    pub python: Option<PathBuf>,
    pub screenpipe: Option<PathBuf>,
    pub ollama: Option<PathBuf>,
    pub hf_home: Option<PathBuf>,
    pub ollama_library: Option<PathBuf>,
    pub ollama_models: PathBuf,
    pub memory: PathBuf,
    pub cache_llm: PathBuf,
    pub cache_assistant: PathBuf,
    pub state_capture: PathBuf,
    pub state_memory_api: PathBuf,
    pub screenpipe_data: PathBuf,
    /// The bearer token screenpipe is started with; its clients send it.
    pub screenpipe_key: String,
    /// The system's default input, from `proninv-helper audio-devices`; used
    /// when the user chose no microphone. (There is no default *output*
    /// here: what the Mac plays is one virtual device to screenpipe,
    /// `SYSTEM_AUDIO_DEVICE`.)
    pub default_input: Option<String>,
    /// AZURE_* and whatever else credentials.env holds.
    pub credentials: Vec<(String, String)>,
}

fn s(v: &str) -> String { v.to_string() }
fn p(v: &PathBuf) -> String { v.to_string_lossy().into_owned() }

fn common_env(rt: &Runtime) -> Vec<(String, String)> {
    let mut env = vec![
        (s("LITELLM_LOCAL_MODEL_COST_MAP"), s("True")),
        (s("OLLAMA_API_BASE"), format!("http://127.0.0.1:{PORT_OLLAMA}")),
        (s("PYTHONUNBUFFERED"), s("1")),
        (s("PYTHONDONTWRITEBYTECODE"), s("1")),
        (s("HOME"), std::env::var("HOME").unwrap_or_default()),
    ];
    env.extend(rt.credentials.iter().cloned());
    env
}

fn python_spec(rt: &Runtime, id: &str, module: &str, stage: u8, port: Option<u16>, env: Vec<(String, String)>) -> Option<ProcessSpec> {
    Some(ProcessSpec {
        id: s(id),
        program: rt.python.clone()?,
        args: vec![s("-m"), s(module)],
        env,
        cwd: None,
        port,
        health_url: port.map(|p| format!("http://127.0.0.1:{p}/health")),
        stage,
        stop_grace: Duration::from_secs(if id == "memory-api" { 20 } else { 5 }),
        keep_stdin: false,
    })
}

/// The freshness setting as memory-api's writer mode; anything unknown is the
/// cheap default.
pub fn writer_mode(freshness: &str) -> &'static str {
    match freshness.trim() {
        "live" => "live",
        "hourly" => "hourly",
        "idle" => "idle",
        _ => "nightly",
    }
}

/// The IANA name of the Mac's time zone: `/etc/localtime` links into a
/// zoneinfo tree ("/var/db/timezone/zoneinfo/Europe/Istanbul"). "UTC" when
/// it cannot be read.
pub fn local_timezone() -> String {
    std::fs::read_link("/etc/localtime").ok().and_then(|p| zone_from_link(&p.to_string_lossy())).unwrap_or_else(|| "UTC".to_string())
}

pub fn zone_from_link(target: &str) -> Option<String> {
    let idx = target.find("zoneinfo/")?;
    let zone = &target[idx + "zoneinfo/".len()..];
    if zone.is_empty() { None } else { Some(zone.to_string()) }
}

/// The microphone the user chose (`Capture::mic_device`), or the system
/// default the helper named; empty when neither is known.
pub fn chosen_input<'a>(capture: &'a crate::settings::Capture, rt: &'a Runtime) -> &'a str {
    let chosen = capture.mic_device.trim();
    if !chosen.is_empty() { chosen } else { rt.default_input.as_deref().unwrap_or("").trim() }
}

/// screenpipe's `--audio-device` values for the two audio switches and the
/// chosen microphone.
///
/// Two things this has to respect (2026-09-22, reading
/// `capture/screenpipe/crates/screenpipe-audio/src/core/device.rs:763-813`):
/// passing no device at all makes screenpipe reuse whatever is pinned in its
/// own `data/config.toml` — the mic-plus-system case did that and captured a
/// device nobody chose; and the `"default"` sentinel means "the system's
/// default input *and* output", but only when it is the single value given
/// (paired with a real name it is dropped and that side is lost). So each
/// side is named, and `"default"` is used only where it says exactly what is
/// wanted — which is also what clears the persisted pin.
pub fn audio_devices(capture: &crate::settings::Capture, rt: &Runtime) -> Vec<String> {
    if !capture.audio_mic && !capture.audio_system {
        return vec![];
    }
    if capture.audio_mic && capture.audio_system && capture.mic_device.trim().is_empty() {
        return vec![s("default")];
    }
    let out = audio_device_names(capture, rt);
    // Nothing could be named (no helper, no defaults): pass the sentinel
    // anyway, or screenpipe quietly records the device in its config.toml.
    if out.is_empty() { vec![s("default")] } else { out }
}

/// What the Mac plays is one virtual device to screenpipe, whatever the
/// speakers are called: on macOS it exposes exactly one output device,
/// `MACOS_OUTPUT_AUDIO_DEVICE_NAME`
/// (capture/screenpipe/crates/screenpipe-audio/src/core/device.rs:24,489).
/// 2026-09-22: the app was passing the CoreAudio default output instead
/// ("MacBook Pro Speakers (output)"), a name screenpipe's device list has
/// never held — `GET /audio/device/status` answered with "System Audio
/// (output)" while a stop for the speakers was cheerfully accepted and did
/// nothing.
pub const SYSTEM_AUDIO_DEVICE: &str = "System Audio (output)";

/// The same devices as screenpipe itself names them ("<device> (input)"),
/// never the sentinel: this is what the start/stop routes and
/// `GET /audio/device/status` speak in.
pub fn audio_device_names(capture: &crate::settings::Capture, rt: &Runtime) -> Vec<String> {
    let mut out = Vec::new();
    if capture.audio_mic {
        let name = chosen_input(capture, rt);
        if !name.is_empty() {
            out.push(format!("{name} (input)"));
        }
    }
    if capture.audio_system {
        out.push(s(SYSTEM_AUDIO_DEVICE));
    }
    out
}

/// Does `POST /audio/device/stop` release the microphone, or only stop the
/// recording behind a session that stays open?
///
/// Measured on the real bundle, 2026-09-22: after the stop no further audio
/// chunk is written (the device reports `is_running=false,
/// is_user_disabled=true`), but the CoreAudio device stays
/// `RunningSomewhere` for as long as screenpipe lives — still true 70 s
/// later — so the macOS microphone indicator stays lit. Only killing
/// screenpipe makes it idle. The switch would be lying, so: `false`. The
/// whole observation is in README.md ("Does a stopped device let go of the
/// microphone?"). It decides one thing only: whether screenpipe is
/// started with audio enabled even when both audio switches are off (so
/// *every* flip is an HTTP post), or whether the all-audio-off case still
/// restarts it with `--disable-audio`.
pub const STOP_RELEASES_THE_MICROPHONE: bool = false;

/// What screenpipe is *started* with: every device either audio switch could
/// ask for, so a flip between the microphone and system audio changes no
/// argument and the supervisor's spec hash stays put (no restart, no second
/// microphone prompt). `None` means `--disable-audio`.
pub fn audio_spec(settings: &Settings, rt: &Runtime) -> Option<Vec<String>> {
    if !STOP_RELEASES_THE_MICROPHONE && !settings.capture.audio_mic && !settings.capture.audio_system {
        return None;
    }
    let mut all = settings.capture.clone();
    all.audio_mic = true;
    all.audio_system = true;
    Some(audio_devices(&all, rt))
}

/// The devices that should be recording right now, given the switches.
pub fn audio_wanted(settings: &Settings, rt: &Runtime) -> Vec<String> {
    audio_device_names(&settings.capture, rt)
}

/// The devices screenpipe enrolls when started from `audio_spec`.
pub fn audio_enrolled(settings: &Settings, rt: &Runtime) -> Vec<String> {
    let mut all = settings.capture.clone();
    all.audio_mic = true;
    all.audio_system = true;
    audio_device_names(&all, rt)
}

/// (start, stop): the posts that bring what screenpipe is recording (`have`)
/// in line with what the switches ask for (`want`). Both empty means the
/// flip needs no HTTP call at all.
pub fn audio_posts(have: &[String], want: &[String]) -> (Vec<String>, Vec<String>) {
    let start = want.iter().filter(|d| !have.contains(d)).cloned().collect();
    let stop = have.iter().filter(|d| !want.contains(d)).cloned().collect();
    (start, stop)
}

pub fn desired(settings: &Settings, rt: &Runtime) -> Vec<ProcessSpec> {
    let mut out = Vec::new();
    let press = settings.press_chain();

    if settings.needs_ollama() {
        if let Some(bin) = rt.ollama.clone() {
            let mut env = vec![
                (s("OLLAMA_HOST"), format!("127.0.0.1:{PORT_OLLAMA}")),
                (s("OLLAMA_MODELS"), p(&rt.ollama_models)),
                (s("OLLAMA_MAX_LOADED_MODELS"), s("1")),
                (s("OLLAMA_KEEP_ALIVE"), s("10m")),
                (s("HOME"), std::env::var("HOME").unwrap_or_default()),
            ];
            if let Some(lib) = &rt.ollama_library {
                env.push((s("OLLAMA_LIBRARY_PATH"), p(lib)));
            }
            out.push(ProcessSpec {
                id: s("ollama"),
                program: bin,
                args: vec![s("serve")],
                env,
                cwd: None,
                port: Some(PORT_OLLAMA),
                health_url: Some(format!("http://127.0.0.1:{PORT_OLLAMA}/api/version")),
                stage: 0,
                stop_grace: Duration::from_secs(10),
                keep_stdin: false,
            });
        }
    }

    let mut env = common_env(rt);
    env.extend([
        (s("MEMORY_STORE"), s("karpathy_llm_wiki")),
        (s("MEMORY_SEGMENTER"), s("slide_boundary")),
        (s("MEMORY_WIKI_CONVENTIONS"), s("lecture")),
        (s("MEMORY_DATA_DIR"), p(&rt.memory)),
        (s("MEMORY_API_STATE_DIR"), p(&rt.state_memory_api)),
        (s("MEMORY_LLM_CACHE_DIR"), p(&rt.cache_llm)),
        (s("MEMORY_API_HOST"), s("127.0.0.1")),
        (s("MEMORY_API_PORT"), PORT_MEMORY_API.to_string()),
        (s("MEMORY_WIKI_MODEL"), settings.writer.model.trim().to_string()),
        (s("MEMORY_WIKI_QUERY_MODEL"), press.clone()),
        (s("MEMORY_WIKI_QUERY_TEMPERATURE"), s("0")),
        (s("MEMORY_LLM_REASONING_EFFORT"), s("minimal")),
        (s("MEMORY_LLM_TEMPERATURE"), s("1")),
        (s("MEMORY_LLM_TIMEOUT_SECONDS"), s("180")),
        (s("MEMORY_OLLAMA_NUM_CTX"), s("16384")),
        (s("MEMORY_API_STALE_AFTER_SECONDS"), s("300")),
        // the writer's cadence (Settings › Memory › Freshness) and its cost controls
        (s("MEMORY_API_IDLE_SECONDS"), s("120")),
        (s("MEMORY_API_NIGHTLY_AT"), s("03:00")),
        // 5000, not 500 (2026-09-24): at slide_boundary granularity one working
        // day is ~700 episodes, and 500 was overflowing on a single replayed
        // day. Overflow no longer deletes, but a cap this low still means the
        // writer silently never sees the morning.
        (s("MEMORY_API_QUEUE_MAX"), s("5000")),
        (s("MEMORY_WIKI_SPECIAL_EVERY_SECONDS"), s("3600")),
    ]);
    if settings.study_condition().is_some() {
        // Study mode only: the search reads the 120 pages nearest the question
        // and a few sources, not the whole index (~44k tokens a search, 2026-10-05).
        env.push((s("MEMORY_WIKI_INDEX_SLICE_LINES"), s("120")));
    }
    out.extend(python_spec(rt, "memory-api", "memory_api", 1, Some(PORT_MEMORY_API), env));

    let mut env = common_env(rt);
    env.extend([
        (s("ASSISTANT_MEMORY_API_BASE_URL"), format!("http://127.0.0.1:{PORT_MEMORY_API}")),
        // the raw store (hybrid memory): screenpipe's own database, with its bearer token;
        // capture off means a refused connection in milliseconds and an empty raw side
        (s("SCREENPIPE_BASE_URL"), format!("http://127.0.0.1:{PORT_SCREENPIPE}")),
        (s("SCREENPIPE_API_KEY"), rt.screenpipe_key.clone()),
        (s("ASSISTANT_RAW_RECENT_MINUTES"), s("20")),
        // the Mac's zone, so a proposal's times are written in it (not UTC)
        (s("ASSISTANT_TIMEZONE"), local_timezone()),
        // Phase 1 of the study only (the wizard's machine on the same network)
        // reaches the assistant from outside; everything else is this Mac's.
        (s("ASSISTANT_HOST"), s(if settings.wizard_on() { "0.0.0.0" } else { "127.0.0.1" })),
        (s("ASSISTANT_PORT"), PORT_ASSISTANT.to_string()),
        (s("ASSISTANT_LLM_T1_MODEL"), press.clone()),
        (s("ASSISTANT_LLM_T2_MODEL"), press.clone()),
        (s("ASSISTANT_LLM_CACHE_DIR"), p(&rt.cache_assistant)),
        // The assistant appends to the SAME ledger the memory writer
        // does, which is what Settings reads for "Spent" -- it is the
        // press that costs, so leaving it out made the line count the
        // wiki writer only (2026-09-23). `llm_tiers._ledger_path` looks
        // for exactly this variable and otherwise falls back beside its
        // own cache dir, which nothing reads.
        (s("MEMORY_LLM_CACHE_DIR"), p(&rt.cache_llm)),
        (s("ASSISTANT_GATE_MAX_CANDIDATES"), s("3")),
        (s("ASSISTANT_LLM_TEMPERATURE"), s("1")),
        (s("ASSISTANT_LLM_TIMEOUT_SECONDS"), s("120")),
        // "GPT-5 mini (low reasoning)" in Settings › Press is low; the rest minimal.
        (s("ASSISTANT_LLM_T1_REASONING_EFFORT"), s(settings.press_effort())),
        (s("ASSISTANT_LLM_T2_REASONING_EFFORT"), s(settings.press_effort())),
        (s("ASSISTANT_MEMORY_TIMEOUT_SECONDS"), s("120")),
        (s("ASSISTANT_PRESS_DEADLINE_SECONDS"), s("45")),
        // A press is about what was just said: the last 60 s before it are
        // the question when there is any, and what follows only when there
        // is not (2026-09-23).
        (s("ASSISTANT_PRESS_LOOKBACK_SECONDS"), s("60")),
        (s("ASSISTANT_PRESS_SETTLE_SECONDS"), s("4")),
        (s("ASSISTANT_CORS_ORIGINS"), s("tauri://localhost,http://tauri.localhost")),
    ]);
    if settings.proactive_on() {
        // Help offered unasked as an everyday setting (2026-10-27): the same
        // loop as the study's proactive condition, with the assistant's own
        // timings (60 s between offers, 120 s after a close), no log, no hold.
        env.push((s("ASSISTANT_PROACTIVE"), s("on")));
        env.push((s("ASSISTANT_PROACTIVE_READER_MODEL"), s("azure/gpt-5-mini,azure/gpt-5-nano")));
        let name = settings.proactive.name.trim();
        if !name.is_empty() {
            env.push((s("ASSISTANT_USER_NAME"), name.to_string()));
        }
    }
    if let Some(condition) = settings.study_condition() {
        // Study mode only (2026-10-05). With it off none of these exist and
        // the assistant's environment is what it always was.
        let log = rt.state_capture.parent().unwrap_or(&rt.state_capture).join("study-log.jsonl");
        env.extend([
            // The room is read by mini, nano behind it (2026-10-06: nano missed
            // the commitment in 1 of 3 live runs, mini 0 of 4; the saving was a
            // fifth of a cent a cue). The card is written by the press model.
            (s("ASSISTANT_PROACTIVE_READER_MODEL"), s("azure/gpt-5-mini,azure/gpt-5-nano")),
            (s("ASSISTANT_STUDY_CONDITION"), s(condition)),
            (s("ASSISTANT_STUDY_PARTICIPANT"), settings.study.participant.trim().to_string()),
            (s("ASSISTANT_STUDY_LOG"), p(&log)),
        ]);
        if !settings.study.persona.trim().is_empty() {
            env.push((s("ASSISTANT_USER_NAME"), settings.study.persona.trim().to_string()));
        }
        if settings.study.voice.trim() == "remote" {
            // the participant on Zoom (assistant/pipeline/voice_map.py, 2026-10-14)
            env.push((s("ASSISTANT_STUDY_VOICE"), s("remote")));
        }
        // A card lives half an hour in a session (2026-10-14: made during the call,
        // it waits unseen through it and then its turn in the queue); before: five minutes.
        // A recall card lives five minutes in a session, like a proposal
        // (2026-10-13, first real block: the T1 card expired at 90 s while
        // the participant was still reading, before it could be rated).
        env.push((s("ASSISTANT_CARD_TTL_SECONDS"), s("1800")));
        // Every card the assistant makes is owed to the participant (2026-10-14):
        // the offers of a call go into the queue together at its end and wait
        // their turn, so none may expire within a work block, and the loop
        // offers again 15 s after an offer and right after a close (the
        // everyday 60 s and 120 s kept cards off the screen until the block was over).
        env.push((s("ASSISTANT_PROPOSAL_TTL_SECONDS"), s("1800")));
        env.push((s("ASSISTANT_PROACTIVE_MIN_GAP_SECONDS"), s("15")));
        env.push((s("ASSISTANT_PROACTIVE_COOLDOWN_SECONDS"), s("0")));
        // The raw store's recent window spans the call the participant just
        // heard through the whole work block: a six-minute call plus three
        // tasks is twenty-five minutes end to end, and the default twenty
        // left T2's press with keyword rows only (2026-10-13: drafted to the
        // wrong person). The window limit grows with it -- two streams at
        // ten-second chunks is 400 rows in half an hour of speech.
        for (k, v) in env.iter_mut() {
            if k == "ASSISTANT_RAW_RECENT_MINUTES" {
                *v = s("35");
            }
        }
        env.push((s("ASSISTANT_RAW_WINDOW_LIMIT"), s("400")));
        if settings.wizard_on() {
            // Phase 1 (2026-10-11): a person answers in place of the model
            // (assistant/pipeline/wizard.py). The decks live beside the
            // session's memory, in the support folder's `decks/`.
            let decks = log.parent().and_then(|state| state.parent()).map(|support| support.join("decks")).unwrap_or_else(|| PathBuf::from("decks"));
            env.extend([
                (s("ASSISTANT_STUDY_WIZARD"), s("1")),
                (s("ASSISTANT_WIZARD_TOKEN"), settings.study.wizard_token.trim().to_string()),
                (s("ASSISTANT_STUDY_DECKS_DIR"), p(&decks)),
            ]);
            if !settings.study.deck.trim().is_empty() {
                env.push((s("ASSISTANT_WIZARD_DECK"), settings.study.deck.trim().to_string()));
            }
        }
    }
    out.extend(python_spec(rt, "assistant", "assistant", 2, Some(PORT_ASSISTANT), env));

    if settings.capture_on() {
        if let Some(bin) = rt.screenpipe.clone() {
            let mut args: Vec<String> = [
                "record", "--data-dir", &p(&rt.screenpipe_data), "--port", &PORT_SCREENPIPE.to_string(), "--disable-telemetry",
                // batch, not realtime (2026-09-22). Realtime transcribes each
                // chunk as it closes: one whisper pass per VAD segment, each
                // padded to whisper's fixed 30 s window, plus a pyannote pass
                // per chunk. Measured on this Mac: 113% CPU sustained and
                // 4,453 of 5,074 chunks left 'pending' -- four fifths of
                // everything heard was recorded and never transcribed, because
                // the sweep that recovers orphans runs in batch mode only.
                // Batch transcribes merged runs in one long-form pass instead.
                //
                // The meeting detector is off, and said with an explicit
                // value because screenpipe persists it (cli/mod.rs), the same
                // trap as vision below. With Zoom merely open (29 Sep, 15:50)
                // it declared a meeting and switched to live meeting
                // transcription: the ordinary chunks stayed untranscribed,
                // the live text went to a table the press does not read, in
                // whatever language whisper guessed per sentence. Batch
                // deferral no longer sits behind the detector
                // (audio_manager/manager.rs, 2026-09-29), so off costs nothing.
                "--transcription-mode", "batch", "--disable-meeting-detector=true",
                // 10 s chunks: only the closed chunk is on disk, so this bounds
                // how soon a press can see what was just said (2026-09-16).
                "--audio-chunk-duration", "10", "--audio-transcription-engine", "whisper-large-v3-turbo-quantized",
            ].iter().map(|a| a.to_string()).collect();
            // screenpipe deletes frames and audio older than this itself (0 keeps forever)
            args.extend([s("--retention-days"), settings.memory.retention_days.to_string()]);
            // proninv's own window is never worth remembering (2026-09-20: a
            // hundred frames of the Home screen rewrote the course overview
            // into a description of the app). `App::` blocks the whole app.
            args.extend([s("--ignored-windows"), s("proninv::")]);
            // The user's exclusion list (Settings › Never capture), password
            // managers by default. `Name::` is screenpipe's "this whole app"
            // pattern, matched case-insensitively as "contains"; a value
            // that already has `::` is an App::Title pattern and goes as is.
            let mut seen = std::collections::HashSet::new();
            for name in &settings.capture.excluded_apps {
                let name = name.trim();
                if name.is_empty() || !seen.insert(name.to_lowercase()) {
                    continue;
                }
                let pattern = if name.contains("::") { name.to_string() } else { format!("{name}::") };
                args.extend([s("--ignored-windows"), pattern]);
            }
            // screenpipe persists "vision disabled" in its own store; only an
            // explicit monitor flag clears it (2026-09-21: Screen on, no frames).
            // Always started paused, whatever the Screen switch says: the switch
            // is posted to `/vision/start|stop` (process.rs `sync_vision`), so a
            // flip changes no argument and never restarts screenpipe -- which
            // used to stop the microphone for the restart too (2026-09-28). A
            // paused screen asks for no permission and touches no display.
            args.extend([s("--use-all-monitors"), s("--vision-paused")]);
            // The audio switches are posted to screenpipe's start/stop routes
            // (process.rs `sync_audio`), not spelled into argv, so a flip does not
            // change the spec hash and nothing restarts.
            match audio_spec(settings, rt) {
                Some(devices) => for d in devices { args.extend([s("--audio-device"), d]); },
                None => args.push(s("--disable-audio")),
            }
            let mut env = vec![(s("HOME"), std::env::var("HOME").unwrap_or_default()), (s("RUST_LOG"), s("info")), (s("SCREENPIPE_API_KEY"), rt.screenpipe_key.clone())];
            if let Some(hf) = &rt.hf_home {
                env.push((s("HF_HOME"), p(hf)));
                env.push((s("HF_HUB_OFFLINE"), s("1")));
            }
            out.push(ProcessSpec {
                id: s("screenpipe"),
                program: bin,
                args,
                env,
                cwd: None,
                port: Some(PORT_SCREENPIPE),
                health_url: Some(format!("http://127.0.0.1:{PORT_SCREENPIPE}/health")),
                stage: 3,
                // screenpipe writes the audio still held in memory before it
                // exits on SIGTERM (2026-09-29); give it the time.
                stop_grace: Duration::from_secs(12),
                keep_stdin: false,
            });
        }
        let mut env = common_env(rt);
        // 2 s, not the services' own 5 s default: a press waits on this
        // chain twice over (window-buffer poll, then forwarder poll), and
        // 10 s of pure polling inside a 45 s deadline is most of the budget.
        // Not 1 s -- window-buffer spends one extra /search per speech turn
        // on `nearest_frame_id`, so its cost scales with turns, and audio
        // chunks close only every 10 s anyway (2026-09-22).
        env.extend([
            (s("SCREENPIPE_BASE_URL"), format!("http://127.0.0.1:{PORT_SCREENPIPE}")),
            (s("SCREENPIPE_API_KEY"), rt.screenpipe_key.clone()),
            (s("CAPTURE_STATE_DIR"), p(&rt.state_capture)),
            (s("WINDOW_BUFFER_POLL_INTERVAL_SECONDS"), s("2")),
        ]);
        out.extend(python_spec(rt, "window-buffer", "window_buffer", 4, None, env));
        let mut env = common_env(rt);
        env.extend([
            (s("CAPTURE_STATE_DIR"), p(&rt.state_capture)),
            (s("MEMORY_SERVER_BASE_URL"), format!("http://127.0.0.1:{PORT_MEMORY_API}")),
            (s("INGEST_FORWARDER_TIMEOUT_SECONDS"), s("900")),
            (s("INGEST_FORWARDER_POLL_INTERVAL_SECONDS"), s("2")),
        ]);
        out.extend(python_spec(rt, "ingest-forwarder", "forwarder", 5, None, env));
    }

    out
}

/// Models the press combobox offers, with why one is not selectable.
#[derive(Clone, Debug, serde::Serialize, PartialEq)]
pub struct ModelChoice {
    pub id: String,
    pub label: String,
    pub local: bool,
    pub available: bool,
    pub reason: Option<String>,
}

pub fn press_choices(has_azure: bool, pulled: &[String]) -> Vec<ModelChoice> {
    let mut out = vec![];
    for m in crate::settings::AZURE_MODELS {
        out.push(ModelChoice {
            id: m.into(),
            label: match m {
                "azure/gpt-5-mini" => "GPT-5 mini, low reasoning (Azure)".into(),
                "azure/gpt-5-nano" => "GPT-5 nano (Azure)".into(),
                "azure/gpt-4.1" => "GPT-4.1 (Azure)".into(),
                _ => m.into(),
            },
            local: false,
            available: has_azure,
            reason: (!has_azure).then(|| s("needs Azure credentials (Settings)")),
        });
    }
    for m in crate::settings::LOCAL_MODELS {
        let tag = crate::settings::ollama_tag(m).unwrap_or(m);
        let have = pulled.iter().any(|t| t == tag || t.trim_end_matches(":latest") == tag);
        out.push(ModelChoice {
            id: m.into(),
            label: format!("{} (local)", match tag { "gemma3:4b" => "Gemma 3 4B", "llama3.2:3b" => "Llama 3.2 3B", "qwen3:8b" => "Qwen3 8B", t => t }),
            local: true,
            available: have,
            reason: (!have).then(|| s("not installed")),
        });
    }
    let _ = is_local;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt() -> Runtime {
        Runtime {
            python: Some(PathBuf::from("/app/python3.12")),
            screenpipe: Some(PathBuf::from("/app/screenpipe")),
            ollama: Some(PathBuf::from("/app/ollama")),
            hf_home: Some(PathBuf::from("/app/models/hf")),
            ollama_library: Some(PathBuf::from("/app/ollama-runtime/lib/ollama")),
            ollama_models: PathBuf::from("/sup/models/ollama"),
            memory: PathBuf::from("/sup/memory"),
            cache_llm: PathBuf::from("/sup/cache/llm"),
            cache_assistant: PathBuf::from("/sup/cache/assistant"),
            state_capture: PathBuf::from("/sup/state/capture"),
            state_memory_api: PathBuf::from("/sup/state/memory-api"),
            screenpipe_data: PathBuf::from("/sup/screenpipe"),
            screenpipe_key: "k3y".into(),
            default_input: Some("MacBook Pro Microphone".into()),
            credentials: vec![("AZURE_API_KEY".into(), "k".into())],
        }
    }
    fn env<'a>(spec: &'a ProcessSpec, key: &str) -> Option<&'a str> {
        spec.env.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    fn by_id<'a>(specs: &'a [ProcessSpec], id: &str) -> Option<&'a ProcessSpec> {
        specs.iter().find(|s| s.id == id)
    }

    #[test]
    fn the_writer_mode_and_the_zone_are_derived_safely() {
        assert_eq!(writer_mode("live"), "live");
        assert_eq!(writer_mode(" hourly "), "hourly");
        // "When idle" (2026-09-23): writes only while the Mac is untouched.
        assert_eq!(writer_mode("idle"), "idle");
        assert_eq!(writer_mode(" idle "), "idle");
        assert_eq!(writer_mode("whenever"), "nightly");
        assert_eq!(zone_from_link("/var/db/timezone/zoneinfo/Europe/Istanbul").as_deref(), Some("Europe/Istanbul"));
        assert_eq!(zone_from_link("/usr/share/zoneinfo/America/New_York").as_deref(), Some("America/New_York"));
        assert_eq!(zone_from_link("/etc/nothing"), None);
    }

    #[test]
    fn defaults_run_ollama_memory_api_and_assistant_only() {
        let specs = desired(&Settings::default(), &rt());
        let ids: Vec<_> = specs.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, vec!["ollama", "memory-api", "assistant"]);
        let m = by_id(&specs, "memory-api").unwrap();
        assert_eq!(env(m, "MEMORY_WIKI_MODEL"), Some("ollama_chat/gemma3:4b"));
        assert_eq!(env(m, "MEMORY_WIKI_QUERY_MODEL"), Some("azure/gpt-5-mini,azure/gpt-5-nano"));
        assert_eq!(env(m, "MEMORY_STORE"), Some("karpathy_llm_wiki"));
        assert_eq!(env(m, "AZURE_API_KEY"), Some("k"));
        assert_eq!(m.stop_grace, Duration::from_secs(20));
        let a = by_id(&specs, "assistant").unwrap();
        assert_eq!(env(a, "ASSISTANT_LLM_T1_MODEL"), Some("azure/gpt-5-mini,azure/gpt-5-nano"));
        assert_eq!(env(a, "ASSISTANT_LLM_T1_REASONING_EFFORT"), Some("low"));
        let o = by_id(&specs, "ollama").unwrap();
        assert_eq!(env(o, "OLLAMA_LIBRARY_PATH"), Some("/app/ollama-runtime/lib/ollama"));
        assert_eq!(env(o, "OLLAMA_MODELS"), Some("/sup/models/ollama"));
    }

    #[test]
    fn capture_switches_map_to_screenpipe_flags() {
        let mut st = Settings::default();
        st.capture.screen = true;
        st.capture.audio_mic = true;
        let specs = desired(&st, &rt());
        let ids: Vec<_> = specs.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, vec!["ollama", "memory-api", "assistant", "screenpipe", "window-buffer", "ingest-forwarder"]);
        let sp = by_id(&specs, "screenpipe").unwrap();
        assert!(!sp.args.contains(&"--disable-vision".to_string()));
        assert!(sp.args.contains(&"--use-all-monitors".to_string()));
        // Microphone on, System audio off, no device chosen: screenpipe is
        // started on the system's default input *and* output (the "default"
        // sentinel) and the System audio switch is posted off, so flipping it
        // on later changes no argument and restarts nothing.
        assert!(sp.args.windows(2).any(|w| w[0] == "--audio-device" && w[1] == "default"));
        assert_eq!(env(sp, "HF_HOME"), Some("/app/models/hf"));
        assert_eq!(env(sp, "SCREENPIPE_API_KEY"), Some("k3y"));
        let a = by_id(&specs, "assistant").unwrap();
        assert_eq!(env(a, "SCREENPIPE_API_KEY"), Some("k3y"));
        assert!(env(a, "ASSISTANT_TIMEZONE").is_some());
        let m = by_id(&specs, "memory-api").unwrap();
        assert_eq!(env(m, "MEMORY_API_WRITER_MODE"), None); // posted live (process.rs sync_writer_mode), so a change restarts nothing
        assert_eq!(env(m, "MEMORY_WIKI_SPECIAL_EVERY_SECONDS"), Some("3600"));
        assert_eq!(env(m, "MEMORY_API_IDLE_SECONDS"), Some("120"));
        assert_eq!(env(a, "SCREENPIPE_BASE_URL"), Some("http://127.0.0.1:3030"));
        // Both services must write the one ledger Settings reads, or the
        // spend line counts the writer and not the press (2026-09-23).
        assert_eq!(env(a, "MEMORY_LLM_CACHE_DIR"), env(m, "MEMORY_LLM_CACHE_DIR"));
        assert!(env(a, "MEMORY_LLM_CACHE_DIR").is_some());
        assert_eq!(env(by_id(&specs, "window-buffer").unwrap(), "SCREENPIPE_API_KEY"), Some("k3y"));
        // Both hops are pinned at 2 s: a press waits on them in series and
        // the services' own default is 5 s each (2026-09-22).
        assert_eq!(env(by_id(&specs, "window-buffer").unwrap(), "WINDOW_BUFFER_POLL_INTERVAL_SECONDS"), Some("2"));
        assert_eq!(env(by_id(&specs, "ingest-forwarder").unwrap(), "INGEST_FORWARDER_POLL_INTERVAL_SECONDS"), Some("2"));
        assert!(sp.args.windows(2).any(|w| w[0] == "--retention-days" && w[1] == "30"));
        // Batch, with the detector explicitly back on. A bare
        // No meeting mode (2026-09-29): an open Zoom stopped the ordinary
        // transcription. Said with a value, since screenpipe persists it.
        assert!(sp.args.windows(2).any(|w| w[0] == "--transcription-mode" && w[1] == "batch"));
        assert!(sp.args.contains(&"--disable-meeting-detector=true".to_string()));
        assert!(!sp.args.contains(&"--disable-meeting-detector".to_string()));
        assert!(sp.args.windows(2).any(|w| w[0] == "--audio-chunk-duration" && w[1] == "10"));
        assert!(sp.args.windows(2).any(|w| w[0] == "--ignored-windows" && w[1] == "proninv::"));
        // The default exclusion list rides along as App:: patterns (2026-09-26).
        assert!(sp.args.windows(2).any(|w| w[0] == "--ignored-windows" && w[1] == "Passwords::"));
        assert!(sp.args.windows(2).any(|w| w[0] == "--ignored-windows" && w[1] == "Keychain Access::"));

        // The user's own list: trimmed, de-duplicated, an App::Title pattern kept as written,
        // and an empty list leaves only proninv itself excluded.
        let mut custom = st.clone();
        custom.capture.excluded_apps = vec![" Signal ".into(), "signal".into(), "".into(), "Safari::bank".into()];
        let sp2 = desired(&custom, &rt()).into_iter().find(|s| s.id == "screenpipe").unwrap();
        let ignored: Vec<&str> = sp2.args.windows(2).filter(|w| w[0] == "--ignored-windows").map(|w| w[1].as_str()).collect();
        assert_eq!(ignored, vec!["proninv::", "Signal::", "Safari::bank"]);
        custom.capture.excluded_apps.clear();
        let sp3 = desired(&custom, &rt()).into_iter().find(|s| s.id == "screenpipe").unwrap();
        let ignored: Vec<&str> = sp3.args.windows(2).filter(|w| w[0] == "--ignored-windows").map(|w| w[1].as_str()).collect();
        assert_eq!(ignored, vec!["proninv::"]);

        st.capture.screen = false;
        st.capture.audio_mic = false;
        st.capture.audio_system = true;
        let sp = desired(&st, &rt()).into_iter().find(|s| s.id == "screenpipe").unwrap();
        // Screen off is not a different argv: vision is always built paused
        // and the switch is posted (2026-09-28).
        assert!(!sp.args.contains(&"--disable-vision".to_string()));
        assert!(sp.args.contains(&"--use-all-monitors".to_string()) && sp.args.contains(&"--vision-paused".to_string()));
        assert!(sp.args.windows(2).any(|w| w[0] == "--audio-device" && w[1] == "default"));

        st.capture.screen = true;
        st.capture.audio_system = false;
        let sp = desired(&st, &rt()).into_iter().find(|s| s.id == "screenpipe").unwrap();
        assert!(sp.args.contains(&"--disable-audio".to_string()));
        assert!(!sp.args.contains(&"--audio-device".to_string()));
    }

    #[test]
    fn an_audio_flip_changes_no_argument_so_nothing_restarts() {
        let mut st = Settings::default();
        st.capture.screen = true;
        st.capture.audio_mic = true;
        let mic_only = desired(&st, &rt());
        st.capture.audio_system = true;
        let both = desired(&st, &rt());
        st.capture.audio_mic = false;
        let system_only = desired(&st, &rt());
        assert_eq!(mic_only, both, "microphone on/off must not change the spec");
        assert_eq!(both, system_only, "system audio on/off must not change the spec");
        // ...but all audio off does, while a stopped device still holds the
        // microphone open (services::STOP_RELEASES_THE_MICROPHONE, README).
        st.capture.audio_system = false;
        let none = desired(&st, &rt());
        assert_eq!(none == both, STOP_RELEASES_THE_MICROPHONE);
    }

    #[test]
    fn a_screen_flip_changes_no_argument_so_nothing_restarts() {
        let mut on = Settings::default();
        on.capture.screen = true;
        on.capture.audio_mic = true;
        let mut off = on.clone();
        off.capture.screen = false;
        let sp = |st: &Settings| desired(st, &rt()).into_iter().find(|s| s.id == "screenpipe").unwrap();
        assert_eq!(sp(&on).hash64(), sp(&off).hash64());
    }

    #[test]
    fn both_switches_on_name_both_devices_and_the_choice_wins() {
        let mut st = Settings::default();
        st.capture.audio_mic = true;
        st.capture.audio_system = true;
        // No choice: the sentinel, which screenpipe reads as "the system's
        // default input and output" — and which clears its persisted pin.
        assert_eq!(audio_devices(&st.capture, &rt()), vec!["default".to_string()]);
        assert_eq!(
            audio_enrolled(&st, &rt()),
            vec!["MacBook Pro Microphone (input)".to_string(), SYSTEM_AUDIO_DEVICE.to_string()]
        );
        // A chosen microphone: both sides named, the choice in place of the default.
        st.capture.mic_device = "Shure MV7".into();
        assert_eq!(
            audio_devices(&st.capture, &rt()),
            vec!["Shure MV7 (input)".to_string(), SYSTEM_AUDIO_DEVICE.to_string()]
        );
        let sp = desired(&st, &rt()).into_iter().find(|s| s.id == "screenpipe").unwrap();
        assert!(sp.args.windows(2).any(|w| w[0] == "--audio-device" && w[1] == "Shure MV7 (input)"));
        assert!(sp.args.windows(2).any(|w| w[0] == "--audio-device" && w[1] == SYSTEM_AUDIO_DEVICE));
        // Microphone only: the choice again, and no output device at all.
        st.capture.audio_system = false;
        assert_eq!(audio_devices(&st.capture, &rt()), vec!["Shure MV7 (input)".to_string()]);
        assert_eq!(audio_wanted(&st, &rt()), vec!["Shure MV7 (input)".to_string()]);
        // Nothing known and nothing chosen: still say something, or screenpipe
        // reuses the device pinned in its own config.toml.
        let mut blind = rt();
        blind.default_input = None;
        st.capture.mic_device = String::new();
        assert_eq!(audio_devices(&st.capture, &blind), vec!["default".to_string()]);
        assert!(audio_wanted(&st, &blind).is_empty());
    }

    #[test]
    fn a_flip_is_a_start_or_a_stop_post_not_a_restart() {
        let mic = "MacBook Pro Microphone (input)".to_string();
        let sys = SYSTEM_AUDIO_DEVICE.to_string();
        let both = vec![mic.clone(), sys.clone()];
        // fresh screenpipe (both enrolled) with only the microphone wanted
        assert_eq!(audio_posts(&both, &[mic.clone()]), (vec![], vec![sys.clone()]));
        // the microphone flipped off, system audio on: one stop, one start
        assert_eq!(audio_posts(&[mic.clone()], &[sys.clone()]), (vec![sys.clone()], vec![mic.clone()]));
        // already right: no call at all
        assert_eq!(audio_posts(&both, &both), (vec![], vec![]));
        // all audio off
        assert_eq!(audio_posts(&both, &[]), (vec![], both.clone()));
    }

    #[test]
    fn writing_off_keeps_the_forwarder_and_changes_no_env() {
        let mut st = Settings::default();
        st.capture.screen = true;
        let on = desired(&st, &rt());
        st.memory.writing = false;
        let off = desired(&st, &rt());
        assert!(by_id(&off, "ingest-forwarder").is_some());
        assert_eq!(on, off);
    }

    #[test]
    fn no_local_model_means_no_ollama() {
        let mut st = Settings::default();
        st.writer.model = "azure/gpt-5-nano".into();
        let specs = desired(&st, &rt());
        let ids: Vec<_> = specs.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, vec!["memory-api", "assistant"]);
    }

    #[test]
    fn missing_python_yields_no_python_services() {
        let mut r = rt();
        r.python = None;
        let specs = desired(&Settings::default(), &r);
        let ids: Vec<_> = specs.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, vec!["ollama"]);
    }

    #[test]
    fn the_everyday_proactive_switch_adds_the_loop_outside_study_mode_only() {
        let rt = rt();
        let mut st = Settings::default();
        st.proactive.enabled = true;
        st.proactive.name = " Fatih ".into();
        let specs = desired(&st, &rt);
        let a = by_id(&specs, "assistant").unwrap();
        assert_eq!(env(a, "ASSISTANT_PROACTIVE"), Some("on"));
        assert_eq!(env(a, "ASSISTANT_USER_NAME"), Some("Fatih"));
        assert_eq!(env(a, "ASSISTANT_PROACTIVE_READER_MODEL"), Some("azure/gpt-5-mini,azure/gpt-5-nano"));
        // the everyday timings are the assistant's defaults: the app sets none
        assert!(env(a, "ASSISTANT_PROACTIVE_MIN_GAP_SECONDS").is_none());
        assert!(env(a, "ASSISTANT_STUDY_CONDITION").is_none());
        // no name: no name rule
        st.proactive.name = "  ".into();
        assert!(env(by_id(&desired(&st, &rt), "assistant").unwrap(), "ASSISTANT_USER_NAME").is_none());
        // study mode on: the study decides, the everyday switch adds nothing
        st.study.enabled = true;
        st.study.condition = "press".into();
        assert!(env(by_id(&desired(&st, &rt), "assistant").unwrap(), "ASSISTANT_PROACTIVE").is_none());
        // and off by default
        assert!(env(by_id(&desired(&Settings::default(), &rt), "assistant").unwrap(), "ASSISTANT_PROACTIVE").is_none());
    }

    #[test]
    fn study_mode_adds_its_environment_and_off_adds_nothing() {
        let off = desired(&Settings::default(), &rt());
        for spec in &off {
            assert!(!spec.env.iter().any(|(k, _)| k.contains("STUDY") || k.contains("PROACTIVE") || k == "MEMORY_WIKI_INDEX_SLICE_LINES"), "{}", spec.id);
        }
        let mut st = Settings::default();
        st.study.enabled = true;
        st.study.participant = "p07".into();
        st.study.condition = "proactive".into();
        let on = desired(&st, &rt());
        let a = by_id(&on, "assistant").unwrap();
        assert_eq!(env(a, "ASSISTANT_STUDY_CONDITION"), Some("proactive"));
        assert!(env(a, "ASSISTANT_STUDY_VOICE").is_none(), "no voice set: the microphone is the person, as always");
        let mut remote = st.clone();
        remote.study.voice = "remote".into();
        let r = desired(&remote, &rt());
        assert_eq!(env(by_id(&r, "assistant").unwrap(), "ASSISTANT_STUDY_VOICE"), Some("remote"), "the participant on Zoom");
        assert_eq!(env(a, "ASSISTANT_STUDY_PARTICIPANT"), Some("p07"));
        assert_eq!(env(a, "ASSISTANT_STUDY_LOG"), Some("/sup/state/study-log.jsonl"));
        assert_eq!(env(a, "ASSISTANT_CARD_TTL_SECONDS"), Some("1800"), "a card made during the call outlives the call and the work block");
        assert_eq!(env(a, "ASSISTANT_PROPOSAL_TTL_SECONDS"), Some("1800"));
        assert_eq!(env(a, "ASSISTANT_PROACTIVE_MIN_GAP_SECONDS"), Some("15"));
        assert_eq!(env(a, "ASSISTANT_PROACTIVE_COOLDOWN_SECONDS"), Some("0"));
        assert_eq!(env(a, "ASSISTANT_RAW_RECENT_MINUTES"), Some("35"), "the raw window spans the call through the work block");
        assert_eq!(env(a, "ASSISTANT_RAW_WINDOW_LIMIT"), Some("400"));
        assert_eq!(env(a, "ASSISTANT_PROACTIVE_READER_MODEL"), Some("azure/gpt-5-mini,azure/gpt-5-nano"));
        assert_eq!(env(by_id(&on, "memory-api").unwrap(), "MEMORY_WIKI_INDEX_SLICE_LINES"), Some("120"));
        // everything else is the same environment
        // The card's life and the raw window are the tuning values study mode changes outside its own keys (2026-10-13).
        let tuned = ["ASSISTANT_CARD_TTL_SECONDS", "ASSISTANT_RAW_RECENT_MINUTES", "ASSISTANT_RAW_WINDOW_LIMIT",
                     "ASSISTANT_PROPOSAL_TTL_SECONDS", "ASSISTANT_PROACTIVE_MIN_GAP_SECONDS", "ASSISTANT_PROACTIVE_COOLDOWN_SECONDS"];
        let strip = |spec: &ProcessSpec| spec.env.iter().filter(|(k, _)| !k.contains("STUDY") && !k.contains("PROACTIVE") && k != "MEMORY_WIKI_INDEX_SLICE_LINES" && !tuned.contains(&k.as_str())).cloned().collect::<Vec<_>>();
        assert_eq!(strip(a), strip(by_id(&off, "assistant").unwrap()));
    }

    #[test]
    fn the_wizard_opens_the_assistant_to_the_network_and_names_its_decks() {
        let mut st = Settings::default();
        st.study.enabled = true;
        st.study.condition = "press".into();
        let plain = desired(&st, &rt());
        let a = by_id(&plain, "assistant").unwrap();
        assert_eq!(env(a, "ASSISTANT_HOST"), Some("127.0.0.1"));
        assert!(env(a, "ASSISTANT_STUDY_WIZARD").is_none() && env(a, "ASSISTANT_WIZARD_TOKEN").is_none());
        st.study.wizard = true;
        st.study.wizard_token = "t0k3n".into();
        let on = desired(&st, &rt());
        let a = by_id(&on, "assistant").unwrap();
        assert_eq!(env(a, "ASSISTANT_HOST"), Some("0.0.0.0"), "the wizard's machine reaches it");
        assert_eq!(env(a, "ASSISTANT_STUDY_WIZARD"), Some("1"));
        assert_eq!(env(a, "ASSISTANT_WIZARD_TOKEN"), Some("t0k3n"));
        assert_eq!(env(a, "ASSISTANT_STUDY_DECKS_DIR"), Some("/sup/decks"), "beside the session's memory");
        assert!(env(a, "ASSISTANT_WIZARD_DECK").is_none(), "no deck chosen: every deck in the folder");
        st.study.deck = "week-14-rollout".into();
        assert_eq!(env(by_id(&desired(&st, &rt()), "assistant").unwrap(), "ASSISTANT_WIZARD_DECK"), Some("week-14-rollout"));
        assert!(env(a, "ASSISTANT_USER_NAME").is_none(), "no persona set");
        st.study.persona = "Leonardo".into();
        assert_eq!(env(by_id(&desired(&st, &rt()), "assistant").unwrap(), "ASSISTANT_USER_NAME"), Some("Leonardo"));
        // the switch without study mode changes nothing
        st.study.enabled = false;
        let off = desired(&st, &rt());
        assert_eq!(env(by_id(&off, "assistant").unwrap(), "ASSISTANT_HOST"), Some("127.0.0.1"));
    }

    #[test]
    fn press_choices_grey_out_what_is_missing() {
        let c = press_choices(false, &["gemma3:4b".into()]);
        assert_eq!(c.len(), 6);
        assert_eq!(c[0].id, "azure/gpt-5-mini", "the default is first");
        assert_eq!(c[0].label, "GPT-5 mini, low reasoning (Azure)");
        assert!(!c[0].available && c[0].reason.is_some());
        assert!(c[3].available && c[3].local);
        assert!(!c[4].available);
    }
}
