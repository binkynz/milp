//! VIPR 1.0 certificate serialization, SHA-256 digesting, and independent exact verification.
//!
//! Provides both streaming VIPR 1.0 writing ([`writer`]) and an independent line-by-line exact
//! rational checker ([`checker`]) implementing the VIPR specification from Kevin K. H. Cheung,
//! Ambros Gleixner, and Daniel E. Steffy (2017), "Verifying Integer Programming Results", IPCO
//! 2017, LNCS 10328, pp. 148-160.

pub mod checker;
pub mod writer;

use sha2::{Digest as _, Sha256};

/// Computes the raw 32-byte SHA-256 digest of serialized certificate `bytes`.
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Formats a 32-byte SHA-256 digest as a lowercase 64-character hexadecimal string.
pub fn hex_digest(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use crate::vipr::{self, checker, writer};

    fn rat(n: i64, d: i64) -> BigRational {
        BigRational::new(BigInt::from(n), BigInt::from(d))
    }

    #[test]
    fn writer_serializes_valid_vipr_certificate_and_matches_checker_and_sha256() {
        // min x s.t. x >= 0 (C0), 2x >= 1 (C1), x integer => optimum is x = 1.
        let problem = writer::Problem::new(
            vec!["x".to_owned()],
            vec![0],
            writer::Direction::Minimise,
            vec![(0, rat(1, 1))],
            vec![
                writer::Constraint::new(
                    "B0L".to_owned(),
                    writer::Sense::AtLeast,
                    rat(0, 1),
                    Some(vec![(0, rat(1, 1))]),
                ),
                writer::Constraint::new(
                    "R0".to_owned(),
                    writer::Sense::AtLeast,
                    rat(1, 1),
                    Some(vec![(0, rat(2, 1))]),
                ),
            ],
            1,
        );
        let derived = writer::Lines::from_derived(&[writer::Derivation::new(
            writer::Constraint::new("D2".to_owned(), writer::Sense::AtLeast, rat(1, 1), None),
            writer::Reason::Rnd(vec![(1, rat(1, 2))]),
        )]);
        let claim = writer::Claim::Range {
            lower: Some(rat(1, 1)),
            upper: Some(rat(1, 1)),
        };
        let solution = [(0, rat(1, 1))];
        let writer = writer::Writer::new(&problem, &derived, &claim, Some(&solution));

        let mut buf = Vec::new();
        writer.write_to(&mut buf).unwrap();
        assert_eq!(writer.byte_len().unwrap(), buf.len() as u64);

        let stream_hash = writer.sha256().unwrap();
        assert_eq!(stream_hash, vipr::sha256(&buf));
        assert_eq!(vipr::hex_digest(&stream_hash).len(), 64);

        let text = String::from_utf8(buf).unwrap();
        assert_eq!(
            checker::Checker::new(&text).check(),
            checker::Verdict::Accepted
        );

        let broken = text.replace("range 1 1", "range 2 2");
        assert!(matches!(
            checker::Checker::new(&broken).check(),
            checker::Verdict::Rejected(_)
        ));
    }
}
