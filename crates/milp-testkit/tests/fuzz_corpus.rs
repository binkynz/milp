#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::path::{Path, PathBuf};

use rand::RngCore as _;
use rand::SeedableRng as _;
use rand_chacha::ChaCha8Rng;

use milp_testkit::fuzz;

fn corpus_dir(target: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("fuzz")
        .join("corpus")
        .join(target)
}

fn sorted_corpus_files(target: &str) -> Vec<PathBuf> {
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

fn replay_dir(target: &str, check: fn(&[u8]) -> Result<(), fuzz::FuzzFailure>) {
    let files = sorted_corpus_files(target);
    for path in &files {
        let bytes = fs::read(path)
            .unwrap_or_else(|e| panic!("failed to read seed {}: {e}", path.display()));
        if let Err(err) = check(&bytes) {
            panic!("seed {} failed {target}: {err}", path.display());
        }
    }
}

#[test]
fn replay_mps_parse_corpus() {
    replay_dir("mps_parse", fuzz::check_mps_parse);
}

#[test]
fn replay_lp_exact_corpus() {
    replay_dir("lp_exact", fuzz::check_lp_exact);
}

#[test]
fn replay_milp_exact_corpus() {
    replay_dir("milp_exact", fuzz::check_milp_exact);
}

#[test]
fn replay_cut_validity_corpus() {
    replay_dir("cut_validity", fuzz::check_cut_validity);
}

#[test]
fn replay_vipr_verify_corpus() {
    replay_dir("vipr_verify", fuzz::check_vipr_verify);
}

#[test]
fn arbitrary_deterministic_byte_streams_pass_all_five_targets() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_F022);
    let mut buf = [0_u8; 256];

    for case in 0..32_usize {
        rng.fill_bytes(&mut buf);
        fuzz::check_mps_parse(&buf)
            .unwrap_or_else(|e| panic!("mps_parse failed on case {case}: {e}"));
        fuzz::check_lp_exact(&buf)
            .unwrap_or_else(|e| panic!("lp_exact failed on case {case}: {e}"));
        fuzz::check_milp_exact(&buf)
            .unwrap_or_else(|e| panic!("milp_exact failed on case {case}: {e}"));
        fuzz::check_cut_validity(&buf)
            .unwrap_or_else(|e| panic!("cut_validity failed on case {case}: {e}"));
        fuzz::check_vipr_verify(&buf)
            .unwrap_or_else(|e| panic!("vipr_verify failed on case {case}: {e}"));
    }
}
