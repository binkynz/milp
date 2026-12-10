//! Shared test helpers, deterministic PRNG, exact verification utilities, gzip encoder,
//! exact brute-force oracle, and structure-aware generators for `milp` integration suites.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;

use milp::{check, exact, model, outcome};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

/// Deterministic SplitMix64 PRNG for reproducible tests with zero external crate dependencies.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Seeds a deterministic `SplitMix64` stream.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Generates the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a deterministic signed integer uniformly distributed in `lo..=hi`.
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = u128::try_from(i128::from(hi) - i128::from(lo) + 1).unwrap_or(1);
        let rem = u128::from(self.next_u64()) % span;
        let delta = i128::try_from(rem).unwrap_or(0);

        i64::try_from(i128::from(lo) + delta).unwrap_or(lo)
    }

    /// Returns a deterministic `usize` uniformly distributed in `lo..=hi`.
    pub fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        if lo >= hi {
            return lo;
        }
        let span = u64::try_from(hi - lo + 1).unwrap_or(1);
        let rem = self.next_u64() % span;

        lo + usize::try_from(rem).unwrap_or(0)
    }

    /// Returns `true` with probability `num / den`.
    pub fn coin(&mut self, num: u64, den: u64) -> bool {
        if den == 0 {
            return false;
        }
        (self.next_u64() % den) < num
    }

    /// Fills `buf` deterministically with pseudo-random bytes.
    pub fn fill_bytes(&mut self, buf: &mut [u8]) {
        let mut idx = 0_usize;
        while idx < buf.len() {
            let bytes = self.next_u64().to_le_bytes();
            let take = bytes.len().min(buf.len() - idx);
            if let (Some(dst), Some(src)) = (buf.get_mut(idx..idx + take), bytes.get(..take)) {
                dst.copy_from_slice(src);
            }
            idx += take;
        }
    }
}

/// Converts a facade [`exact::Rational`] to [`BigRational`].
pub fn to_big_rational(value: &exact::Rational) -> BigRational {
    value.to_big()
}

/// Converts a [`BigRational`] into a facade [`exact::Rational`].
pub fn to_facade_rational(value: &BigRational) -> exact::Rational {
    exact::Rational::from_big(value.clone())
}

/// Parses an integer or `num/den` ratio string into `BigRational`.
pub fn big_rat(num: i64, den: i64) -> BigRational {
    BigRational::new(BigInt::from(num), BigInt::from(den))
}

/// Verifies core invariants on any solve [`outcome::Outcome`] against `built`.
pub fn assert_outcome_valid(label: &str, built: &model::BuiltModel, out: &outcome::Outcome) {
    check::check_outcome(built, out)
        .unwrap_or_else(|err| panic!("{label}: check_outcome rejected outcome: {err}"));

    match out {
        outcome::Outcome::Optimal(opt) => {
            assert_eq!(
                out.objective(),
                Some(opt.objective()),
                "{label}: objective mismatch"
            );
            assert_eq!(
                out.dual_bound(),
                Some(opt.objective()),
                "{label}: Optimal must report tight dual_bound"
            );
            assert!(
                opt.levels()
                    .iter()
                    .all(|lvl| lvl.status == outcome::LevelStatus::Optimal),
                "{label}: Optimal must settle every level as Optimal"
            );
        }
        outcome::Outcome::Feasible(feas) => {
            assert!(
                out.solution().is_some(),
                "{label}: Outcome::Feasible must carry a primal solution"
            );
            let primary_sense = feas.levels().first().and_then(|lvl| built.sense(lvl.level));
            if let (Some(db), Some(sense)) = (feas.dual_bound(), primary_sense) {
                match sense {
                    model::Sense::Minimize => assert!(
                        db <= feas.objective(),
                        "{label}: Minimize dual_bound {db} > objective {}",
                        feas.objective()
                    ),
                    model::Sense::Maximize => assert!(
                        db >= feas.objective(),
                        "{label}: Maximize dual_bound {db} < objective {}",
                        feas.objective()
                    ),
                    _ => unreachable!("unexpected Sense variant"),
                }
            }
        }
        outcome::Outcome::Infeasible(_) => {
            assert!(
                out.solution().is_none(),
                "{label}: Infeasible must not carry a primal solution"
            );
        }
        outcome::Outcome::Unbounded(unb) => {
            if let Some(ray) = unb.ray() {
                check::check_ray(built, unb.base_solution(), ray)
                    .unwrap_or_else(|err| panic!("{label}: invalid unbounded ray: {err}"));
            }
        }
        outcome::Outcome::Unknown(unk) => {
            assert!(
                out.solution().is_none(),
                "{label}: Unknown must not carry a primal solution"
            );
            if let Some(ray) = unk.ray() {
                check::check_ray(built, None, ray)
                    .unwrap_or_else(|err| panic!("{label}: invalid Unknown ray: {err}"));
            }
        }
        _ => panic!("{label}: unexpected Outcome variant"),
    }
}

/// Returns a unique temporary file path in `std::env::temp_dir()`.
pub fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("{prefix}_{}_{seq}.{ext}", std::process::id()))
}

/// Returns the committed fuzz corpus directory for `target`.
pub fn corpus_dir(target: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fuzz")
        .join("corpus")
        .join(target)
}

/// Returns sorted corpus seed file paths under `fuzz/corpus/<target>`.
pub fn sorted_corpus_files(target: &str) -> Vec<PathBuf> {
    let dir = corpus_dir(target);
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to read corpus directory {}: {e}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_file())
        .collect();
    paths.sort();
    assert!(
        !paths.is_empty(),
        "corpus directory {} must contain committed seeds",
        dir.display()
    );

    paths
}

/// Writes `payload` as a valid RFC 1952 gzip file using RFC 1951 uncompressed deflate blocks,
/// without requiring external compression dependencies.
pub fn write_gzip_stored(path: &Path, payload: &[u8]) -> std::io::Result<()> {
    let mut gz = Vec::with_capacity(payload.len() + 32);
    // RFC 1952 10-byte gzip header: ID1, ID2, CM=8(deflate), FLG=0, MTIME=0, XFL=0, OS=255.
    gz.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff]);

    if payload.is_empty() {
        gz.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
    } else {
        let chunks = payload.chunks(u16::MAX as usize);
        let total_chunks = payload.len().div_ceil(u16::MAX as usize);
        for (idx, chunk) in chunks.enumerate() {
            let is_final = u8::from(idx + 1 == total_chunks);
            let len = u16::try_from(chunk.len()).unwrap_or(u16::MAX);
            let nlen = !len;
            gz.push(is_final);
            gz.extend_from_slice(&len.to_le_bytes());
            gz.extend_from_slice(&nlen.to_le_bytes());
            gz.extend_from_slice(chunk);
        }
    }

    let crc = crc32_ieee(payload);
    let isize_u32 = u32::try_from(payload.len() & 0xffff_ffff).unwrap_or(0);
    gz.extend_from_slice(&crc.to_le_bytes());
    gz.extend_from_slice(&isize_u32.to_le_bytes());

    fs::write(path, gz)
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }

    !crc
}
