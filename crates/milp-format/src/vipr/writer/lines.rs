//! Chunked UTF-8 buffer of formatted VIPR 1.0 derivation lines.

use std::io;

/// Chunked UTF-8 buffer of formatted VIPR 1.0 derivation lines.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lines {
    chunks: Vec<String>,
    count: usize,
    bytes: u64,
}

impl Lines {
    const CHUNK: usize = 1 << 20;

    /// Creates an empty formatted derivation buffer.
    #[must_use]
    pub fn new() -> Lines {
        Lines::default()
    }

    /// Formats a slice of derivations into a new `Lines` buffer.
    #[must_use]
    pub fn from_derived(derived: &[super::Derivation]) -> Lines {
        let mut lines = Lines::new();
        for line in derived {
            lines.push(line);
        }
        lines
    }

    /// Number of stored derivation lines.
    #[must_use]
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if no derivation lines are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Total serialized byte length across all stored lines.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Formats and appends `line` without enforcing a byte cap.
    pub fn push(&mut self, line: &super::Derivation) {
        self.push_line_unchecked(&format!("{line}"));
    }

    /// Appends one pre-formatted line (without trailing newline), returning `false` if `cap`
    /// would be exceeded.
    pub fn push_line(&mut self, line: &str, cap: Option<u64>) -> bool {
        let added = u64::try_from(line.len())
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        if cap.is_some_and(|limit| self.bytes.saturating_add(added) > limit) {
            return false;
        }
        self.push_line_unchecked(line);
        true
    }

    fn push_line_unchecked(&mut self, line: &str) {
        let need = line.len().saturating_add(1);
        if self
            .chunks
            .last()
            .is_none_or(|c| !c.is_empty() && c.len().saturating_add(need) > Lines::CHUNK)
        {
            let cap = if self.chunks.is_empty() {
                need
            } else {
                Lines::CHUNK.max(need)
            };
            self.chunks.push(String::with_capacity(cap));
        }
        if let Some(chunk) = self.chunks.last_mut() {
            chunk.push_str(line);
            chunk.push('\n');
        }
        self.count = self.count.saturating_add(1);
        self.bytes = self
            .bytes
            .saturating_add(u64::try_from(need).unwrap_or(u64::MAX));
    }

    /// Appends all chunks from `other` onto `self`.
    pub fn append(&mut self, other: Lines) {
        self.chunks.extend(other.chunks);
        self.count = self.count.saturating_add(other.count);
        self.bytes = self.bytes.saturating_add(other.bytes);
    }

    /// Iterates over every stored derivation line without its trailing newline.
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.chunks.iter().flat_map(|chunk| chunk.lines())
    }

    /// Writes all stored chunks verbatim to `out`.
    pub fn write_to(&self, out: &mut impl io::Write) -> io::Result<()> {
        for chunk in &self.chunks {
            out.write_all(chunk.as_bytes())?;
        }
        Ok(())
    }
}
