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

mod borrow_bag;
mod cfg_test_in_prod;
mod engine_layers;
mod exact_purity;
mod field_visibility;
mod float_partial_eq;
mod foreign_free_fn;
mod mixed_scratch_owner;
mod redundant_len_field;
mod struct_field_limit;
mod swallowed_conversion;
mod swallowed_invariant;
mod tuple_params;
mod util;

#[unsafe(no_mangle)]
pub extern "Rust" fn register_lints(sess: &rustc_session::Session, lint_store: &mut rustc_lint::LintStore) {
    dylint_linting::init_config(sess);

    lint_store.register_lints(&[
        field_visibility::MIXED_FIELD_VISIBILITY,
        tuple_params::TUPLE_REF_PARAMS,
        borrow_bag::MUT_BORROW_BAG,
        swallowed_invariant::SWALLOWED_INVARIANT_ERROR,
        cfg_test_in_prod::CFG_TEST_IN_PROD,
        cfg_test_in_prod::FORBID_DYLINT_SUPPRESSION,
        engine_layers::ENGINE_MODULE_LAYERS,
        exact_purity::EXACT_CRATE_PURITY,
        float_partial_eq::DERIVED_FLOAT_PARTIAL_EQ,
        float_partial_eq::DERIVED_FLOAT_PARTIAL_ORD,
        swallowed_conversion::SWALLOWED_CONVERSION_ERROR,
        foreign_free_fn::FOREIGN_FREE_FN,
        foreign_free_fn::ORPHAN_FREE_FN,
        struct_field_limit::STRUCT_FIELD_LIMIT,
        redundant_len_field::REDUNDANT_LEN_FIELD,
        mixed_scratch_owner::MIXED_SCRATCH_OWNER,
    ]);

    lint_store.register_pre_expansion_lint_pass(Box::new(|| {
        Box::new(cfg_test_in_prod::CfgTestInProd)
    }));

    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(field_visibility::FieldVisibility)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(tuple_params::TupleRefParams)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(borrow_bag::MutBorrowBag)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(swallowed_invariant::SwallowedInvariantError)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(engine_layers::EngineModuleLayers::default())
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(exact_purity::ExactCratePurity)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(float_partial_eq::DerivedFloatPartialEq)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(swallowed_conversion::SwallowedConversionError)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(foreign_free_fn::ForeignFreeFn)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(struct_field_limit::StructFieldLimit)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(redundant_len_field::RedundantLenField)
    }));
    lint_store.register_late_lint_pass(Box::new(|_| {
        Box::new(mixed_scratch_owner::MixedScratchOwner)
    }));
}

#[test]
fn ui() {
    dylint_testing::ui::Test::src_base(env!("CARGO_PKG_NAME"), "ui")
        .rustc_flags(["--edition=2024"])
        .run();
}
