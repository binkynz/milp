use rustc_hir::{Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};

use crate::util::{emit_hir_lint, is_enforced_crate, is_in_test_code};

declare_lint! {
    /// Rejects structs with more than 8 fields in enforced crates.
    pub STRUCT_FIELD_LIMIT,
    Deny,
    "struct has more than 8 fields"
}

declare_lint_pass!(StructFieldLimit => [STRUCT_FIELD_LIMIT]);

const MAX_FIELDS: usize = 8;

impl<'tcx> LateLintPass<'tcx> for StructFieldLimit {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Struct(ident, _generics, variant_data) = item.kind else {
            return;
        };
        if !is_enforced_crate(cx)
            || item.span.from_expansion()
            || is_in_test_code(cx, item.hir_id())
        {
            return;
        }
        let field_count = variant_data.fields().len();
        if field_count > MAX_FIELDS {
            emit_hir_lint(
                cx,
                STRUCT_FIELD_LIMIT,
                item.span,
                format!("struct `{ident}` has {field_count} fields (limit is {MAX_FIELDS})"),
                Some(
                    "group related fields into cohesive sub-structs or algebraic enums".into(),
                ),
            );
        }
    }
}
