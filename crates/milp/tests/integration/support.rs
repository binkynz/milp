//! Shared test helpers, deterministic PRNG, exact verification utilities, gzip encoder,
//! exact brute-force oracle, and structure-aware generators for `milp` integration suites.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, dead_code)]

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::str::FromStr as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use milp::{check, exact, model, outcome};
pub use milp_testkit::SplitMix64;

#[path = "support/generator.rs"]
pub mod generator;
#[path = "support/oracle.rs"]
pub mod oracle;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

/// Converts a facade [`exact::Rational`] to [`BigRational`].
pub fn to_big_rational(value: &exact::Rational) -> num_rational::BigRational {
    num_rational::BigRational::from_str(&value.to_string())
        .expect("exact rational Display parses as BigRational")
}

/// Converts a [`BigRational`] into a facade [`exact::Rational`].
pub fn to_facade_rational(value: &num_rational::BigRational) -> exact::Rational {
    exact::Rational::from_str(&value.to_string())
        .expect("BigRational Display parses as exact rational")
}

/// Parses an integer or `num/den` ratio string into `BigRational`.
pub fn big_rat(num: i64, den: i64) -> num_rational::BigRational {
    num_rational::BigRational::new(num_bigint::BigInt::from(num), num_bigint::BigInt::from(den))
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

/// Returns a unique temporary file path in `std::env::temp_dir()`, panicking on collision.
pub fn unique_temp_path(prefix: &str, ext: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = if ext.is_empty() {
        format!("{prefix}_{pid}_{stamp}_{seq}")
    } else {
        format!("{prefix}_{pid}_{stamp}_{seq}.{ext}")
    };
    let path = std::env::temp_dir().join(name);
    assert!(
        !path.exists(),
        "unique temporary path unexpectedly exists: {}",
        path.display()
    );
    path
}

/// RAII guard for a uniquely created temporary file removed on drop.
pub struct TempFile(PathBuf);

impl TempFile {
    /// Atomically creates a new empty temporary file, panicking on collision.
    pub fn create(prefix: &str, ext: &str) -> Self {
        let path = unique_temp_path(prefix, ext);
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap_or_else(|e| panic!("failed to create temp file {}: {e}", path.display()));
        Self(path)
    }

    /// Returns the path of the temporary file.
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// RAII guard for a uniquely created temporary directory removed recursively on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    /// Atomically creates a new temporary directory, panicking on collision.
    pub fn create(prefix: &str) -> Self {
        let path = unique_temp_path(prefix, "");
        fs::create_dir(&path)
            .unwrap_or_else(|e| panic!("failed to create temp dir {}: {e}", path.display()));
        Self(path)
    }

    /// Returns the path of the temporary directory.
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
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
