#![feature(rustc_private)]
#![feature(default_field_values)]
#![warn(unused_extern_crates)]

extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_lint;
extern crate rustc_lint_defs;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;

dylint_linting::dylint_library!();

mod api_hygiene;
mod float_derives;
mod layer_dag;
mod must_propagate;
mod no_float_zone;
mod test_isolation;
mod util;

#[unsafe(no_mangle)]
pub extern "Rust" fn register_lints(
    sess: &rustc_session::Session,
    lint_store: &mut rustc_lint::LintStore,
) {
    dylint_linting::init_config(sess);

    lint_store.register_lints(&[
        float_derives::DERIVED_FLOAT_PARTIAL_EQ,
        float_derives::DERIVED_FLOAT_PARTIAL_ORD,
        no_float_zone::NO_FLOAT_IN_EXACT_ZONE,
        must_propagate::SWALLOWED_MUST_PROPAGATE_ERROR,
        must_propagate::SWALLOWED_CONVERSION_ERROR,
        test_isolation::CFG_TEST_IN_PROD,
        test_isolation::FORBID_DYLINT_SUPPRESSION,
        test_isolation::RESTRICTED_PUB_IN_PATH,
        test_isolation::INDEXING_SLICING_ALLOWLIST,
        api_hygiene::MIXED_FIELD_VISIBILITY,
        api_hygiene::TUPLE_REF_PARAMS,
        api_hygiene::MUT_BORROW_BAG,
        api_hygiene::NAN_SENTINEL,
        layer_dag::MODULE_LAYERS,
    ]);

    lint_store.register_pre_expansion_lint_pass(Box::new(|| {
        Box::new(test_isolation::TestIsolation::from_config())
    }));

    lint_store.register_late_lint_pass(Box::new(|_| Box::new(float_derives::FloatDerives)));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(no_float_zone::NoFloatInExactZone::from_config())
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(must_propagate::MustPropagate::from_config())
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(api_hygiene::ApiHygiene::from_config())
    }));
    lint_store.register_late_lint_pass(Box::new(|_| Box::new(layer_dag::LayerDag::from_config())));
}

#[cfg(test)]
#[test]
fn ui() {
    let default_toml = r#"
[no_float_zone]
crates = { exact_zone = ["codec_a", "codec_b", "codec::nested_ok"] }

[must_propagate]
error_types = ["core_lib::err::Fatal"]
check_try_conversions = true

[test_isolation]
unsuppressable_dylint_libs = ["sample_dylint"]

[indexing_slicing_allowlist]
allowed_modules = ["idx_check::kernel"]

[api_hygiene]
max_mut_borrows = 3
nan_allowed_modules = ["nan_check::allowed"]

[layer_dag.crates.layered_strict]
prefix = "engine"
allow_same_rank = false
root_layers = [
    { rank = 3, module = "api" },
]
layers = [
    { rank = 0, module = "base" },
    { rank = 1, module = "mid_a" },
    { rank = 1, module = "mid_b" },
    { rank = 2, module = "top" },
]

[layer_dag.crates.layered_same_rank]
prefix = "engine"
allow_same_rank = true
root_layers = [
    { rank = 0, module = "err" },
    { rank = 2, module = "facade" },
]
layers = [
    { rank = 1, module = "alpha" },
    { rank = 1, module = "beta" },
]

[layer_dag.crates.layered_flat]
allow_same_rank = false
layers = [
    { rank = 0, module = "base" },
    { rank = 1, module = "mid" },
    { rank = 2, module = "top" },
]
"#;

    dylint_testing::ui::Test::src_base(env!("CARGO_PKG_NAME"), "ui")
        .rustc_flags(["--edition=2024"])
        .dylint_toml(default_toml)
        .run();
}
