//! Validated lowercase SHA-256 content digest.

use std::fmt;

use sha2::{Digest as _, Sha256};

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Validated 32-byte SHA-256 digest supporting exact equality, parsing, and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest([u8; 32]);

impl Digest {
    /// Computes the SHA-256 digest of `bytes`.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        let hash = Sha256::digest(bytes);
        let mut out = [0_u8; 32];
        for (dst, src) in out.iter_mut().zip(hash) {
            *dst = src;
        }
        Self(out)
    }

    /// Parses a 64-character hexadecimal SHA-256 digest.
    ///
    /// # Panics
    ///
    /// Panics if `hex` is not exactly 64 ASCII hex characters.
    #[must_use]
    pub fn parse(hex: &str) -> Self {
        let bytes = hex.as_bytes();
        assert!(
            bytes.len() == 64,
            "invalid SHA-256 digest `{hex}`: expected 64 hex chars"
        );
        let mut out = [0_u8; 32];
        for (slot, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            let [hi_b, lo_b] = *pair else {
                panic!("invalid SHA-256 digest `{hex}`");
            };
            let hi = Self::nibble(hi_b)
                .unwrap_or_else(|| panic!("invalid hex digit in SHA-256 digest `{hex}`"));
            let lo = Self::nibble(lo_b)
                .unwrap_or_else(|| panic!("invalid hex digit in SHA-256 digest `{hex}`"));
            *slot = (hi << 4) | lo;
        }
        Self(out)
    }

    /// Borrows the raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Returns `true` when `bytes` hashes to `self`.
    #[must_use]
    pub fn matches(&self, bytes: &[u8]) -> bool {
        Self::of(bytes) == *self
    }

    /// Verifies that `bytes` hashes to `self`.
    ///
    /// # Panics
    ///
    /// Panics if the computed digest differs from `self`.
    pub fn verify(&self, name: &str, bytes: &[u8]) {
        let found = Self::of(bytes);
        assert_eq!(found, *self, "{name}: SHA-256 mismatch");
    }

    const fn nibble(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            b'A'..=b'F' => Some(byte - b'A' + 10),
            _ => None,
        }
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            let hi = HEX_DIGITS
                .get(usize::from(byte >> 4))
                .copied()
                .ok_or(fmt::Error)?;
            let lo = HEX_DIGITS
                .get(usize::from(byte & 0x0f))
                .copied()
                .ok_or(fmt::Error)?;
            f.write_str(std::str::from_utf8(&[hi, lo]).map_err(|_| fmt::Error)?)?;
        }
        Ok(())
    }
}
