use milp::options;

const _A: options::WorkUnits = milp::work_units!(0);
const _B: options::TimeLimit = milp::time_limit!(0 ms);
const _C: options::TimeLimit = milp::time_limit!(25 h);
const _D: options::ProofMemoryLimit = milp::proof_memory!(0 MiB);
const _E: options::TreeMemoryLimit = milp::tree_memory!(8 MiB);
const _F: options::ToleranceRatio = milp::tolerance_ratio!(3 / 2);

fn main() {}
