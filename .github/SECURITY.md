# Security Policy

## Supported Versions

During pre-1.0 development, security and soundness fixes are applied to the active development branch and released in the next version tag.

## Reporting a Vulnerability or Soundness Issue

Please report security vulnerabilities—especially denial-of-service inputs in parsers, unexpected panics on untrusted problem files, or exactness/soundness bugs producing invalid optimality or infeasibility claims—privately through GitHub Security Advisories for `binkynz/milp`.

When reporting, please include:

- The affected crate(s) and commit or release version.
- A minimal synthetic reproduction (do not attach proprietary or large `.mps` datasets).
- Expected versus observed status, bound, solution, or certificate verification output.

We aim to acknowledge reports promptly and coordinate a fix before public disclosure.
