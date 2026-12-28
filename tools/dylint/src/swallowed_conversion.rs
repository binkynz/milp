use rustc_hir::{Expr, ExprKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_middle::ty::{self, Ty};
use rustc_span::sym;

use crate::util::{
    def_path_segments, emit_hir_lint, is_diagnostic_adt, is_enforced_crate, is_in_test_code,
    is_result_ok_pat,
};

declare_lint! {
    /// Rejects silently defaulting a `TryFrom`/`TryInto` conversion error or `TryFromIntError`.
    pub SWALLOWED_CONVERSION_ERROR,
    Deny,
    "silently defaulting a fallible conversion with `.unwrap_or*()`"
}

declare_lint_pass!(SwallowedConversionError => [SWALLOWED_CONVERSION_ERROR]);

const SWALLOW_METHODS: &[&str] = &[
    "unwrap_or",
    "unwrap_or_default",
    "unwrap_or_else",
    "map_or",
    "map_or_else",
];

fn is_try_conversion_trait(cx: &LateContext<'_>, trait_def_id: rustc_hir::def_id::DefId) -> bool {
    cx.tcx.get_diagnostic_item(sym::TryFrom) == Some(trait_def_id)
        || cx.tcx.get_diagnostic_item(sym::TryInto) == Some(trait_def_id)
}

fn is_try_conversion_expr<'tcx>(cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) -> bool {
    let expr = expr.peel_blocks().peel_drop_temps();
    let typeck = cx.typeck_results();
    let def_id = match expr.kind {
        ExprKind::Call(callee, _) => match typeck.expr_ty_opt(callee).map(Ty::kind) {
            Some(ty::FnDef(def_id, _)) => *def_id,
            _ => return false,
        },
        ExprKind::MethodCall(..) => {
            let Some(def_id) = typeck.type_dependent_def_id(expr.hir_id) else {
                return false;
            };
            def_id
        }
        _ => return false,
    };
    cx.tcx
        .trait_of_assoc(def_id)
        .is_some_and(|trait_id| is_try_conversion_trait(cx, trait_id))
}

fn is_try_from_int_result<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(adt_def, args) = *ty.peel_refs().kind() else {
        return false;
    };
    if !is_diagnostic_adt(cx, adt_def, sym::Result) {
        return false;
    }
    let ty::Adt(err_adt, _) = *args.type_at(1).kind() else {
        return false;
    };
    let krate = cx.tcx.crate_name(err_adt.did().krate);
    matches!(krate.as_str(), "core" | "std")
        && def_path_segments(cx, err_adt.did())
            .last()
            .is_some_and(|seg| seg == "TryFromIntError")
}

fn unwrap_ok_call<'tcx>(expr: &'tcx Expr<'tcx>) -> Option<&'tcx Expr<'tcx>> {
    let ExprKind::MethodCall(seg, inner, [], _) = expr.peel_blocks().peel_drop_temps().kind else {
        return None;
    };
    (seg.ident.name.as_str() == "ok").then_some(inner)
}

impl<'tcx> LateLintPass<'tcx> for SwallowedConversionError {
    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) {
        if expr.span.from_expansion()
            || expr.span.in_external_macro(cx.tcx.sess.source_map())
            || is_in_test_code(cx, expr.hir_id)
        {
            return;
        }
        match expr.kind {
            ExprKind::MethodCall(seg, receiver, _args, _span) => {
                let method = seg.ident.name.as_str();
                if !SWALLOW_METHODS.contains(&method) {
                    return;
                }
                let recv_ty = cx.typeck_results().expr_ty(receiver);
                if is_try_conversion_expr(cx, receiver) || is_try_from_int_result(cx, recv_ty) {
                    emit_hir_lint(
                        cx,
                        SWALLOWED_CONVERSION_ERROR,
                        expr.span,
                        format!(
                            "`.{method}()` silently discards a fallible conversion error in `{recv_ty}`"
                        ),
                        Some(
                            "propagate the error with `?`, return a `Result`/`Option` via `.ok()`, or use a canonical helper in `milp_core::util`".into(),
                        ),
                    );
                    return;
                }
                if is_enforced_crate(cx)
                    && let Some(inner) = unwrap_ok_call(receiver)
                {
                    let inner_ty = cx.typeck_results().expr_ty(inner);
                    if is_try_conversion_expr(cx, inner) || is_try_from_int_result(cx, inner_ty) {
                        emit_hir_lint(
                            cx,
                            SWALLOWED_CONVERSION_ERROR,
                            expr.span,
                            format!(
                                "`.ok().{method}()` silently discards a fallible conversion error in `{inner_ty}`"
                            ),
                            Some(
                                "propagate the error with `?`, return an `Option`, or use a canonical helper in `milp_core::util`".into(),
                            ),
                        );
                    }
                }
            }
            ExprKind::Let(let_expr) => {
                if !is_enforced_crate(cx) || !is_result_ok_pat(cx, let_expr.pat) {
                    return;
                }
                let init_ty = cx.typeck_results().expr_ty(let_expr.init);
                if is_try_conversion_expr(cx, let_expr.init) || is_try_from_int_result(cx, init_ty)
                {
                    emit_hir_lint(
                        cx,
                        SWALLOWED_CONVERSION_ERROR,
                        expr.span,
                        format!(
                            "`let Ok(...)` silently discards a fallible conversion error in `{init_ty}`"
                        ),
                        Some(
                            "propagate the error with `?`, match explicitly on `Err`, or use a canonical helper in `milp_core::util`".into(),
                        ),
                    );
                }
            }
            _ => {}
        }
    }
}
