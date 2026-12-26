//! MPS parsing/writing, direct [`milp_core::problem::Problem`] IR and
//! [`milp_core::raw::RawModel`] lowering, exact solution codecs, and VIPR 1.0 certificate tools.
//!
//! All numeric literals are parsed into exact [`milp_exact::decimal::Decimal`] or
//! [`milp_exact::number::Rational`] values so that formatting, lowering, solution
//! serialization, and proof verification never lose precision through intermediate floating-point
//! conversion.
#![cfg_attr(
    feature = "mps",
    doc = "\nMPS parsing, lowering, and gzip solution I/O live in [`mps`] (via [`mps::to_problem`], preserving `INDICATORS` as native indicator constraints and binary `SOS` `S1` sets as native cardinality constraints)."
)]
#![cfg_attr(
    not(feature = "mps"),
    doc = "\nEnable the `mps` feature to access `mps` parsing/lowering and gzip solution I/O."
)]
#![cfg_attr(
    feature = "vipr",
    doc = "\nVIPR 1.0 proof export and checking live in [`vipr`]."
)]
#![cfg_attr(
    not(feature = "vipr"),
    doc = "\nEnable the `vipr` feature to access `vipr` proof export and verification."
)]
#![cfg_attr(
    feature = "mps",
    doc = r#"
# Example

```
use milp_format::mps;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = "\
NAME          TINY
ROWS
 N  OBJ
 L  R0
COLUMNS
    x0        OBJ       1
    x0        R0        1
RHS
    rhs       R0        4
ENDATA
";
    let parsed = mps::Mps::parse(text)?;
    let problem = mps::to_problem(&parsed)?;
    assert_eq!(problem.columns().len(), 1);
    assert_eq!(problem.constraints().linear_count(), 1);
    Ok(())
}
```"#
)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "mps")]
#[cfg_attr(docsrs, doc(cfg(feature = "mps")))]
pub mod mps;
pub mod sol;

#[cfg(feature = "vipr")]
#[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
pub mod vipr;

#[cfg(feature = "mps")]
pub(crate) const MAX_DECOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;

#[cfg(feature = "mps")]
pub(crate) fn decode_gzip(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    decode_gzip_with_limit(bytes, MAX_DECOMPRESSED_BYTES)
}

#[cfg(feature = "mps")]
fn decode_gzip_with_limit(bytes: &[u8], max_bytes: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read as _;

    let mut out = Vec::new();
    let limit = max_bytes.saturating_add(1);
    flate2::read::GzDecoder::new(bytes)
        .take(limit)
        .read_to_end(&mut out)?;
    if u64::try_from(out.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("gzip stream exceeds {max_bytes}-byte decompression limit"),
        ));
    }
    Ok(out)
}

#[cfg(all(test, feature = "mps"))]
mod tests {
    use std::io::Write as _;

    #[test]
    fn decode_gzip_rejects_streams_exceeding_limit() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(&[b'a'; 128]).unwrap();
        let gz = encoder.finish().unwrap();

        assert_eq!(super::decode_gzip_with_limit(&gz, 128).unwrap().len(), 128);
        assert!(super::decode_gzip_with_limit(&gz, 127).is_err());
    }
}
