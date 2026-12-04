#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! Run drawn lexicographic programs through the session under the certificate setting and check
//! every level's written proof and manifest against brute-force enumeration.

mod bounded;
mod capping;
mod checks;
mod components;
mod fixture;
mod implied;
mod levels;
mod mutants;
mod points;
mod replays;
