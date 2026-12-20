use milp::options;

fn main() {
    let mut cert = options::Certification::new();
    // Uncertified search settings do not exist on Certification at compile time.
    cert.presolve = options::Presolve::Enabled;
}
