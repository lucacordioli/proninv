//! Where proninv keeps its things and where it finds what it ships.
//!
//! Two roots. The **support dir** (`~/Library/Application Support/proninv`)
//! holds everything the user owns: settings, rules, credentials, the memory,
//! caches, per-process state and logs, and the Ollama model store. The
//! **resources dir** (`proninv.app/Contents/Resources`) holds what the bundle
//! ships read-only: the Python runtime, Ollama's libraries, every model, and
//! the seed memory. Binaries live in `Contents/MacOS` next to the app.
//!
//! In development nothing is bundled, so each lookup falls back in order:
//! `Contents/MacOS/<name>` → `apps/proninv/binaries/<name>-<target>` (what
//! `scripts/build-bundle.sh stage` produces) → the repository build or
//! Homebrew; resources `Contents/Resources/<rel>` → `apps/proninv/dist/<rel>`.
//! So `cargo tauri dev` works after one staging, and the same code runs in
//! the signed bundle.
//!
//! `seed()` is the first-launch step: it copies screenpipe's VAD and speaker
//! models into the cache dir screenpipe reads (that path cannot be changed by
//! env), links the bundled Ollama store into the support dir (hard links on
//! the same volume, so the 10 GB are not stored twice), and copies the course
//! memory and the shared LLM cache if the memory dir is empty. Every step is
//! idempotent and skips files that already exist.

use std::fs;
use std::path::{Path, PathBuf};

const TARGET: &str = "aarch64-apple-darwin";
#[allow(dead_code)]
pub const OLLAMA_MODELS: [&str; 3] = ["gemma3:4b", "llama3.2:3b", "qwen3:8b"];

#[derive(Clone, Debug)]
pub struct Paths {
    support: PathBuf,
    resources: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
    home: PathBuf,
}

#[derive(Debug, Default, serde::Serialize)]
pub struct SeedReport {
    pub screenpipe_files: usize,
    pub ollama_blobs: usize,
    pub memory_seeded: bool,
    pub cache_files: usize,
    pub notes: Vec<String>,
}

impl Paths {
    /// The real layout: support dir under the user's Library, resources from
    /// the running bundle when there is one.
    pub fn from_app(app: &tauri::AppHandle) -> Self {
        use tauri::Manager;
        let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()));
        let support = std::env::var("PRONINV_SUPPORT_DIR").map(PathBuf::from).unwrap_or_else(|_| home.join("Library/Application Support/proninv"));
        let resources = app.path().resource_dir().ok().filter(|p| p.join("python").is_dir() || p.join("models").is_dir());
        let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
        Self { support, resources, exe_dir, home }
    }

    /// An explicit layout, for tests and scripts.
    pub fn with(support: PathBuf, resources: Option<PathBuf>, exe_dir: Option<PathBuf>, home: PathBuf) -> Self {
        Self { support, resources, exe_dir, home }
    }

    // ---- the user's things -------------------------------------------------

    pub fn support(&self) -> &Path { &self.support }
    pub fn settings(&self) -> PathBuf { self.support.join("settings.json") }
    pub fn rules(&self) -> PathBuf { self.support.join("rules.md") }
    pub fn credentials(&self) -> PathBuf { self.support.join("credentials.env") }
    /// MEMORY_DATA_DIR; `PRONINV_MEMORY_DIR` overrides it for the tour and capture tests.
    pub fn memory(&self) -> PathBuf { std::env::var("PRONINV_MEMORY_DIR").map(PathBuf::from).unwrap_or_else(|_| self.support.join("memory")) }
    pub fn cache_llm(&self) -> PathBuf { self.support.join("cache/llm") }
    pub fn cache_assistant(&self) -> PathBuf { self.support.join("cache/assistant") }
    pub fn state_capture(&self) -> PathBuf { self.support.join("state/capture") }
    pub fn state_memory_api(&self) -> PathBuf { self.support.join("state/memory-api") }
    pub fn screenpipe_data(&self) -> PathBuf { self.support.join("screenpipe") }
    pub fn logs(&self) -> PathBuf { self.support.join("logs") }
    /// OLLAMA_MODELS: the writable store, seeded from the bundle.
    pub fn ollama_models(&self) -> PathBuf { self.support.join("models/ollama") }
    /// Where screenpipe keeps its VAD and speaker models (`dirs::cache_dir()/screenpipe`).
    pub fn screenpipe_cache(&self) -> PathBuf { self.home.join("Library/Caches/screenpipe") }

    /// The bearer token screenpipe requires on every API call (0.4.15+, even
    /// from localhost): minted once per install into `state/screenpipe-api-key`
    /// (mode 0600) and handed to screenpipe, the window buffer and the app's
    /// own queries.
    pub fn screenpipe_key(&self) -> String {
        use std::os::unix::fs::PermissionsExt;
        // One minting at a time (2026-10-12): on a fresh support folder the
        // supervisor and the status refresher both found no key, both minted
        // one and both wrote it -- screenpipe was started with the first and
        // the file kept the second, so the app's own queries were refused.
        static MINT: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = MINT.lock().unwrap_or_else(|e| e.into_inner());
        let path = self.support.join("state/screenpipe-api-key");
        if let Ok(k) = fs::read_to_string(&path) {
            let k = k.trim().to_string();
            if k.len() >= 16 {
                return k;
            }
        }
        let mut bytes = [0u8; 24];
        if let Ok(mut f) = fs::File::open("/dev/urandom") {
            use std::io::Read;
            let _ = f.read_exact(&mut bytes);
        }
        let key: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let _ = fs::create_dir_all(path.parent().unwrap());
        if fs::write(&path, &key).is_ok() {
            let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
        }
        key
    }

    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        for d in [self.support.clone(), self.memory(), self.cache_llm(), self.cache_assistant(), self.state_capture(), self.state_memory_api(), self.screenpipe_data(), self.logs(), self.ollama_models()] {
            fs::create_dir_all(d)?;
        }
        Ok(())
    }

    // ---- what the bundle ships ------------------------------------------------

    fn repo_root() -> PathBuf {
        if let Ok(p) = std::env::var("PRONINV_REPO") {
            return PathBuf::from(p);
        }
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap_or_else(|_| PathBuf::from("."))
    }
    fn staging() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf() }

    /// A shipped resource: `Contents/Resources/<rel>`, else `apps/proninv/dist/<rel>`.
    pub fn resource(&self, rel: &str) -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Some(r) = &self.resources { candidates.push(r.join(rel)); }
        candidates.push(Self::staging().join("dist").join(rel));
        candidates.into_iter().find(|p| p.exists())
    }

    /// A shipped executable: `Contents/MacOS/<name>`, else the staged
    /// `binaries/<name>-<target>`, else the repository build or Homebrew.
    pub fn binary(&self, name: &str) -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Some(d) = &self.exe_dir { candidates.push(d.join(name)); }
        candidates.push(Self::staging().join("binaries").join(format!("{name}-{TARGET}")));
        match name {
            "screenpipe" => candidates.push(Self::repo_root().join("capture/screenpipe/target/release-dev/screenpipe")),
            "proninv-helper" => candidates.push(Self::staging().join("helpers/proninv-helper")),
            _ => {}
        }
        for dir in ["/opt/homebrew/bin", "/usr/local/bin"] {
            candidates.push(Path::new(dir).join(name));
        }
        candidates.into_iter().find(|p| p.is_file())
    }

    /// The bundled Python (python-build-standalone 3.12 with the services installed).
    pub fn python(&self) -> Option<PathBuf> {
        self.resource("python/bin/python3.12").or_else(|| {
            // Development without staging: the repository venv, if the services are installed there.
            let venv = Self::repo_root().join(".venv/bin/python");
            venv.is_file().then_some(venv)
        })
    }

    /// HF_HOME for screenpipe: the hf-hub cache with the whisper weights inside.
    pub fn hf_home(&self) -> Option<PathBuf> { self.resource("models/hf") }
    /// OLLAMA_LIBRARY_PATH: llama-server and the Metal libraries.
    pub fn ollama_library(&self) -> Option<PathBuf> { self.resource("ollama-runtime/lib/ollama") }

    // ---- first launch ---------------------------------------------------------

    pub fn seed(&self) -> Result<SeedReport, String> {
        self.ensure_dirs().map_err(|e| format!("support dir: {e}"))?;
        let mut report = SeedReport::default();
        // screenpipe's caches: it looks only in ~/Library/Caches/screenpipe.
        if let Some(src) = self.resource("models/screenpipe") {
            for sub in ["vad", "models"] {
                let from = src.join(sub);
                if from.is_dir() {
                    report.screenpipe_files += copy_missing(&from, &self.screenpipe_cache().join(sub), false).map_err(|e| format!("screenpipe cache: {e}"))?;
                }
            }
        } else {
            report.notes.push("no bundled screenpipe models; screenpipe will download them".into());
        }
        // the Ollama store: link the blobs, copy the manifests.
        if let Some(src) = self.resource("models/ollama") {
            let dst = self.ollama_models();
            if let Some(need) = missing_bytes(&src.join("blobs"), &dst.join("blobs")) {
                if !same_volume(&src, &dst) {
                    if let Some(free) = free_bytes(&dst) {
                        if free < need + 2_000_000_000 {
                            return Err(format!("not enough free disk to install the local models: need {} GB, {} GB free", need / 1_000_000_000, free / 1_000_000_000));
                        }
                    }
                }
            }
            report.ollama_blobs += copy_missing(&src.join("blobs"), &dst.join("blobs"), true).map_err(|e| format!("ollama blobs: {e}"))?;
            copy_missing(&src.join("manifests"), &dst.join("manifests"), false).map_err(|e| format!("ollama manifests: {e}"))?;
        } else {
            report.notes.push("no bundled Ollama models; they must be pulled".into());
        }
        // the course memory, only into an empty memory dir.
        let memory = self.memory();
        let empty = fs::read_dir(&memory).map(|mut d| d.next().is_none()).unwrap_or(true);
        if empty {
            if let Some(src) = self.resource("seed/memory") {
                copy_missing(&src, &memory, false).map_err(|e| format!("seed memory: {e}"))?;
                report.memory_seeded = true;
            }
        }
        if let Some(src) = self.resource("seed/llm-cache") {
            report.cache_files += copy_missing(&src, &self.cache_llm(), false).map_err(|e| format!("seed cache: {e}"))?;
        }
        Ok(report)
    }
}

/// Copies (or hard-links) every file under `from` that is missing under `to`.
/// Returns how many files were added.
fn copy_missing(from: &Path, to: &Path, link: bool) -> std::io::Result<usize> {
    let mut n = 0;
    if !from.is_dir() {
        return Ok(0);
    }
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let src = entry.path();
        let dst = to.join(entry.file_name());
        if src.is_dir() {
            n += copy_missing(&src, &dst, link)?;
        } else if !dst.exists() {
            if link && fs::hard_link(&src, &dst).is_ok() {
                n += 1;
            } else {
                fs::copy(&src, &dst)?;
                n += 1;
            }
        }
    }
    Ok(n)
}

fn missing_bytes(from: &Path, to: &Path) -> Option<u64> {
    let mut total = 0;
    for entry in fs::read_dir(from).ok()? {
        let entry = entry.ok()?;
        if !to.join(entry.file_name()).exists() {
            total += entry.metadata().ok()?.len();
        }
    }
    Some(total)
}

fn same_volume(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let dev = |p: &Path| {
        let mut p = p.to_path_buf();
        while !p.exists() {
            if !p.pop() { return None; }
        }
        fs::metadata(p).ok().map(|m| m.dev())
    };
    matches!((dev(a), dev(b)), (Some(x), Some(y)) if x == y)
}

/// Free bytes on the volume of `path`, via `df` (no extra crate for one call).
fn free_bytes(path: &Path) -> Option<u64> {
    let mut p = path.to_path_buf();
    while !p.exists() {
        if !p.pop() { return None; }
    }
    let out = std::process::Command::new("/bin/df").arg("-k").arg(&p).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    let avail: u64 = line.split_whitespace().nth(3)?.parse().ok()?;
    Some(avail * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("proninv-paths-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }
    fn write(p: &Path, s: &str) {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, s).unwrap();
    }

    #[test]
    fn support_layout_is_under_one_dir() {
        let root = temp("layout");
        let p = Paths::with(root.join("support"), None, None, root.clone());
        assert_eq!(p.settings(), root.join("support/settings.json"));
        assert_eq!(p.ollama_models(), root.join("support/models/ollama"));
        assert_eq!(p.screenpipe_cache(), root.join("Library/Caches/screenpipe"));
        p.ensure_dirs().unwrap();
        assert!(p.logs().is_dir() && p.cache_llm().is_dir());
    }

    #[test]
    fn screenpipe_key_is_minted_once_and_private() {
        use std::os::unix::fs::PermissionsExt;
        let root = temp("key");
        let p = Paths::with(root.join("support"), None, None, root.clone());
        let k1 = p.screenpipe_key();
        assert_eq!(k1.len(), 48);
        assert_eq!(p.screenpipe_key(), k1);
        assert_eq!(fs::metadata(root.join("support/state/screenpipe-api-key")).unwrap().permissions().mode() & 0o777, 0o600);
    }

    #[test]
    fn binary_prefers_the_bundle_then_staging() {
        let root = temp("binary");
        let exe_dir = root.join("Contents/MacOS");
        write(&exe_dir.join("ollama"), "");
        let p = Paths::with(root.join("support"), None, Some(exe_dir.clone()), root.clone());
        assert_eq!(p.binary("ollama"), Some(exe_dir.join("ollama")));
        // an unknown name that is nowhere resolves to nothing
        assert_eq!(p.binary("no-such-tool-xyz"), None);
    }

    #[test]
    fn resource_prefers_the_bundle() {
        let root = temp("resource");
        let res = root.join("Contents/Resources");
        write(&res.join("python/bin/python3.12"), "");
        let p = Paths::with(root.join("support"), Some(res.clone()), None, root.clone());
        assert_eq!(p.python(), Some(res.join("python/bin/python3.12")));
        assert_eq!(p.resource("no/such/thing"), None);
    }

    #[test]
    fn seed_links_models_and_copies_memory_once() {
        let root = temp("seed");
        let res = root.join("Contents/Resources");
        write(&res.join("models/screenpipe/vad/silero.onnx"), "vad");
        write(&res.join("models/ollama/blobs/sha256-aaa"), "blob");
        write(&res.join("models/ollama/manifests/registry.ollama.ai/library/gemma3/4b"), "{}");
        write(&res.join("seed/memory/wiki/index.md"), "# index");
        write(&res.join("seed/llm-cache/abc.json"), "{}");
        let p = Paths::with(root.join("support"), Some(res), None, root.clone());

        let r = p.seed().unwrap();
        assert_eq!((r.screenpipe_files, r.ollama_blobs, r.memory_seeded, r.cache_files), (1, 1, true, 1));
        assert!(p.screenpipe_cache().join("vad/silero.onnx").is_file());
        assert!(p.ollama_models().join("blobs/sha256-aaa").is_file());
        assert!(p.ollama_models().join("manifests/registry.ollama.ai/library/gemma3/4b").is_file());
        assert!(p.memory().join("wiki/index.md").is_file());

        // the user edits the memory; a second seed touches nothing
        write(&p.memory().join("wiki/index.md"), "# mine");
        let r = p.seed().unwrap();
        assert_eq!((r.screenpipe_files, r.ollama_blobs, r.memory_seeded, r.cache_files), (0, 0, false, 0));
        assert_eq!(fs::read_to_string(p.memory().join("wiki/index.md")).unwrap(), "# mine");
    }
}
