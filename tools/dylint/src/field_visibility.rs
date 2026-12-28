use rustc_hir::{Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};

use crate::util::{emit_hir_lint, is_in_test_code};

declare_lint! {
    /// Rejects structs whose fields do not all share one visibility.
    pub MIXED_FIELD_VISIBILITY,
    Deny,
    "struct fields do not share one uniform visibility"
}

declare_lint_pass!(FieldVisibility => [MIXED_FIELD_VISIBILITY]);

impl<'tcx> LateLintPass<'tcx> for FieldVisibility {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Struct(ident, _generics, variant_data) = item.kind else {
            return;
        };
        if item.span.from_expansion() || is_in_test_code(cx, item.hir_id()) {
            return;
        }
        let Some((first, rest)) = variant_data.fields().split_first() else {
            return;
        };
        let expected = cx.tcx.visibility(first.def_id);
        if rest
            .iter()
            .any(|field| cx.tcx.visibility(field.def_id) != expected)
        {
            emit_hir_lint(
                cx,
                MIXED_FIELD_VISIBILITY,
                item.span,
                format!("struct `{ident}` mixes field visibilities"),
                Some(
                    "give every field the same visibility: all `pub`, all `pub(crate)`, all `pub(super)`, or all private".into(),
                ),
            );
        }
    }
}
