use milp::options;

fn main() {
    let mut cert = options::CertifiedOptions::new();
    // Uncertified modes do not exist on CertifiedOptions at compile time.
    cert.presolve = options::Effort::Standard;
}
