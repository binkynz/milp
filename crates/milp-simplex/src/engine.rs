//! Internal LP engine organized as a strictly downward layered DAG.
//!
//! Every module under `engine` depends only on `milp-exact`, `milp-core`, lower-ranked
//! root modules (`error`, `counter`, `slot`, `policy`, `model`, `cert`), and strictly
//! lower-ranked engine layers:
//!
//! `scale(5) <- bound(6) <- factor(7) <- state(8) <- kernel(9) <- phase(10) <- cert(11)`
//! `<- presolve(12) <- {primal, dual, barrier}(13) <- {crossover, sifting}(14)`.

pub(crate) mod barrier;
pub(crate) mod bound;
pub(crate) mod crossover;
pub(crate) mod dual;
pub(crate) mod factor;
pub(crate) mod kernel;
pub(crate) mod phase;
pub(crate) mod presolve;
pub(crate) mod primal;
pub(crate) mod scale;
pub(crate) mod sifting;
pub(crate) mod state;
