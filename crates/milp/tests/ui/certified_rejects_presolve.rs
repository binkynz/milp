use milp::options;

fn main() {
    let mut cert = options::CertifiedOptions::new(options::memory_limit!(64 MiB));
    // Uncertified modes do not exist on CertifiedOptions at compile time.
    cert.presolve = options::Presolve::Enabled;
}
