//! Shared byte-limit options and bounded stream readers.

use std::io::{BufRead, Read};
use std::num::NonZeroUsize;

use milp_core::util::usize_to_u64;

use crate::error::{Error, Format};

/// Limits controlling bounded input ingestion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadOptions {
    /// Optional cap on input bytes read from the stream.
    pub max_bytes: Option<NonZeroUsize>,
}

/// Tracks remaining byte allowance across one or more bounded reads.
pub(crate) struct ByteBudget {
    max_bytes: Option<NonZeroUsize>,
    read: usize,
}

impl ByteBudget {
    /// Creates a new byte budget with an optional cap.
    pub(crate) const fn new(max_bytes: Option<NonZeroUsize>) -> ByteBudget {
        ByteBudget { max_bytes, read: 0 }
    }

    /// Reads the entire stream, failing with [`Error::InputTooLarge`] once the cap is exceeded.
    #[cfg(feature = "mps")]
    pub(crate) fn read_all<R: Read>(
        &mut self,
        mut reader: R,
        format: Format,
        context: &'static str,
    ) -> Result<Vec<u8>, Error> {
        let mut bytes = Vec::new();
        let error = |source| Error::Io { context, source };
        let Some(limit) = self.max_bytes else {
            reader.read_to_end(&mut bytes).map_err(error)?;
            self.read = self.read.saturating_add(bytes.len());
            return Ok(bytes);
        };
        // One byte past the cap distinguishes an input ending at the cap from a longer one.
        let remaining = limit.get().saturating_sub(self.read);
        let cap = usize_to_u64(remaining).saturating_add(1);
        reader.take(cap).read_to_end(&mut bytes).map_err(error)?;
        self.read = self.read.saturating_add(bytes.len());
        if self.read > limit.get() {
            return Err(Error::InputTooLarge {
                format,
                limit: limit.get(),
            });
        }
        Ok(bytes)
    }

    /// Appends up to the next newline byte into `buf`, failing before exceeding the cap.
    pub(crate) fn read_line<R: BufRead>(
        &mut self,
        reader: &mut R,
        buf: &mut Vec<u8>,
        format: Format,
        context: &'static str,
    ) -> Result<usize, Error> {
        let error = |source| Error::Io { context, source };
        let count = match self.max_bytes {
            Some(limit) => {
                // One byte past the cap detects input strictly larger than the configured limit
                // even when no newline terminator appears.
                let remaining = limit.get().saturating_sub(self.read);
                let cap = usize_to_u64(remaining).saturating_add(1);
                reader.take(cap).read_until(b'\n', buf).map_err(error)?
            }
            None => reader.read_until(b'\n', buf).map_err(error)?,
        };
        self.read = self.read.saturating_add(count);
        if let Some(limit) = self.max_bytes
            && self.read > limit.get()
        {
            return Err(Error::InputTooLarge {
                format,
                limit: limit.get(),
            });
        }
        Ok(count)
    }
}
