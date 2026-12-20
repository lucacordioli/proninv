//! One log file per supervised process under `logs/`, rotated at 5 MB
//! (`<id>.log` -> `<id>.1.log`, one generation kept), and a tail for the UI.

use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

const ROTATE_AT: u64 = 5 * 1024 * 1024;

pub struct ProcessLog {
    path: PathBuf,
    file: Option<fs::File>,
}

impl ProcessLog {
    pub fn open(dir: &Path, id: &str) -> ProcessLog {
        let _ = fs::create_dir_all(dir);
        ProcessLog { path: dir.join(format!("{id}.log")), file: None }
    }

    pub fn path(&self) -> &Path { &self.path }

    fn file(&mut self) -> Option<&mut fs::File> {
        if self.file.is_none() {
            self.file = fs::OpenOptions::new().create(true).append(true).open(&self.path).ok();
        }
        self.file.as_mut()
    }

    pub fn line(&mut self, text: &str) {
        self.rotate_if_needed();
        if let Some(f) = self.file() {
            let _ = writeln!(f, "{text}");
        }
    }

    /// Something the supervisor itself notes (start, stop, crash), marked so it stands out from the process's own output.
    pub fn note(&mut self, text: &str) {
        self.line(&format!("[proninv] {text}"));
    }

    fn rotate_if_needed(&mut self) {
        let size = fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        if size < ROTATE_AT {
            return;
        }
        self.file = None;
        let old = self.path.with_extension("1.log");
        let _ = fs::rename(&self.path, old);
    }

    /// The last `n` lines of the current file.
    pub fn tail(&self, n: usize) -> Vec<String> {
        tail(&self.path, n)
    }
}

pub fn tail(path: &Path, n: usize) -> Vec<String> {
    let Ok(f) = fs::File::open(path) else { return vec![] };
    let mut ring: std::collections::VecDeque<String> = std::collections::VecDeque::with_capacity(n + 1);
    for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
        if ring.len() == n {
            ring.pop_front();
        }
        ring.push_back(line);
    }
    ring.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_tails_and_rotates() {
        let dir = std::env::temp_dir().join(format!("proninv-logs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut log = ProcessLog::open(&dir, "memory-api");
        for i in 0..5 {
            log.line(&format!("line {i}"));
        }
        log.note("started");
        assert_eq!(log.tail(2), vec!["line 4".to_string(), "[proninv] started".to_string()]);
        // grow past the limit, then the next write rotates
        {
            let mut f = fs::OpenOptions::new().append(true).open(log.path()).unwrap();
            f.write_all(&vec![b'x'; ROTATE_AT as usize]).unwrap();
        }
        log.line("after");
        assert!(dir.join("memory-api.1.log").exists());
        assert_eq!(log.tail(10), vec!["after".to_string()]);
    }
}
