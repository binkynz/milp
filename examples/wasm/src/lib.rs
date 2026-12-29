//! WebAssembly bindings shell for the `milp` exact-certified solver.

#![deny(missing_docs)]

use wasm_bindgen::prelude::wasm_bindgen;

/// Returns the version string of the bundled `milp` solver crate.
#[wasm_bindgen]
#[must_use]
pub fn version() -> String {
    milp::version().to_owned()
}
