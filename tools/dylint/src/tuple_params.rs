use rustc_hir::def_id::LocalDefId;
use rustc_hir::intravisit::FnKind;
use rustc_hir::{Body, FnDecl};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_middle::ty;
use rustc_span::Span;

use crate::util::{emit_hir_lint, is_in_test_code};

declare_lint! {
    /// Rejects function parameters whose type is a tuple containing two or more references.
    pub TUPLE_REF_PARAMS,
    Deny,
    "function parameter is a tuple containing 2 or more reference types"
}

declare_lint_pass!(TupleRefParams => [TUPLE_REF_PARAMS]);

impl<'tcx> LateLintPass<'tcx> for TupleRefParams {
    fn check_fn(
        &mut self,
        cx: &LateContext<'tcx>,
        fn_kind: FnKind<'tcx>,
        _decl: &'tcx FnDecl<'tcx>,
        body: &'tcx Body<'tcx>,
        _span: Span,
        _def_id: LocalDefId,
    ) {
        if matches!(fn_kind, FnKind::Closure) {
            return;
        }
        let typeck = cx.typeck_results();
        for param in body.params {
            let ty::Tuple(elems) = typeck.pat_ty(param.pat).kind() else {
                continue;
            };
            let ref_count = elems.iter().filter(|elem| elem.is_ref()).count();
            if ref_count < 2
                || param.span.from_expansion()
                || is_in_test_code(cx, param.pat.hir_id)
            {
                continue;
            }
            emit_hir_lint(
                cx,
                TUPLE_REF_PARAMS,
                param.span,
                format!("function parameter is a tuple containing {ref_count} reference types"),
                Some(
                    "pass separate parameters or a named context struct instead of packing references in a tuple".into(),
                ),
            );
        }
    }
}
