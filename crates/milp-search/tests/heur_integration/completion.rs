// The completion of a point's integer values, against every point of tiny programs' boxes: the
// filling of the continuous columns, the settling of the integer ones, columns of no known
// kind, and points that stand above a held limit.

mod derived;
mod filling;
mod held;
use super::construction::instance;
mod oracle;
mod settling;

const SEEDS: u64 = 3_000;
const READING: u64 = 1_000_000;
