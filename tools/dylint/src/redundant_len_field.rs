use rustc_hir::{Item, ItemKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_middle::ty::{self, Ty, UintTy};
use rustc_span::sym;

use crate::util::{
    emit_hir_lint, is_diagnostic_adt, is_enforced_crate, is_in_test_code, peel_option_box,
};

declare_lint! {
    /// Rejects structs that store a redundant integer length/count field alongside a collection.
    pub REDUNDANT_LEN_FIELD,
    Deny,
    "struct holds a redundant integer length or count field alongside a collection"
}

declare_lint_pass!(RedundantLenField => [REDUNDANT_LEN_FIELD]);

const COLLECTION_TYPES: &[&str] = &["Vec", "IndexVec", "BTreeMap", "Lines"];

fn is_redundant_name(name: &str) -> bool {
    matches!(name, "dim" | "len" | "original_vars" | "original_rows") || name.ends_with("_count")
}

fn is_count_int(ty: Ty<'_>) -> bool {
    matches!(ty.kind(), ty::Uint(UintTy::Usize | UintTy::U32 | UintTy::U64))
}

fn is_collection_field<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> bool {
    let peeled = peel_option_box(cx, ty.peel_refs());
    let ty::Adt(adt_def, _) = *peeled.kind() else {
        return false;
    };
    if is_diagnostic_adt(cx, adt_def, sym::Vec) {
        return true;
    }
    COLLECTION_TYPES.contains(&cx.tcx.item_name(adt_def.did()).as_str())
}

impl<'tcx> LateLintPass<'tcx> for RedundantLenField {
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
        let fields = variant_data.fields();
        let has_collection = fields.iter().any(|field| {
            let ty = cx
                .tcx
                .type_of(field.def_id)
                .instantiate_identity()
                .skip_normalization();
            is_collection_field(cx, ty)
        });
        if !has_collection {
            return;
        }
        for field in fields {
            let name = field.ident.name.as_str();
            if !is_redundant_name(name) {
                continue;
            }
            let ty = cx
                .tcx
                .type_of(field.def_id)
                .instantiate_identity()
                .skip_normalization();
            if is_count_int(ty) {
                emit_hir_lint(
                    cx,
                    REDUNDANT_LEN_FIELD,
                    field.span,
                    format!(
                        "struct `{ident}` stores `{name}: {ty}` alongside a collection field"
                    ),
                    Some(
                        "derive lengths from the owning collection instead of caching a separate counter".into(),
                    ),
                );
            }
        }
    }
}
