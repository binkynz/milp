use std::collections::BTreeSet;

use rustc_hir::def_id::DefPathHash;
use rustc_hir::{Expr, ExprKind, HirId, PatKind, Stmt, StmtKind};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_middle::ty::{self, GenericArgKind, Ty};
use rustc_span::{Span, sym};

use crate::util::{
    def_path_segments, emit_hir_lint, is_diagnostic_adt, is_enforced_crate, is_in_test_code,
    is_result_ok_pat,
};

declare_lint! {
    /// Rejects discarding or defaulting a `Result<_, E>` whose error type transitively contains
    /// `milp_core::invariant::Error`.
    pub SWALLOWED_INVARIANT_ERROR,
    Deny,
    "swallowing a `Result` whose error type contains `milp_core::invariant::Error`"
}

declare_lint_pass!(SwallowedInvariantError => [SWALLOWED_INVARIANT_ERROR]);

const SWALLOW_METHODS: &[&str] = &[
    "ok",
    "unwrap_or",
    "unwrap_or_default",
    "unwrap_or_else",
    "map_or",
    "map_or_else",
];

/// Returns `true` if `ty` mentions an invariant error in its type structure or, transitively, in
/// the fields of any type it mentions.
///
/// `Ty::walk` always covers references, tuples, arrays, slices and generic arguments. Only the
/// descent into fields is guarded by `visited`, so `Wrapper<InvariantError>` is still found after
/// `Wrapper<OtherError>`. The guard holds `DefPathHash` because `DefId` is not `Ord`.
fn contains_invariant<'tcx>(
    cx: &LateContext<'tcx>,
    ty: Ty<'tcx>,
    visited: &mut BTreeSet<DefPathHash>,
) -> bool {
    ty.walk().any(|arg| {
        let GenericArgKind::Type(inner) = arg.kind() else {
            return false;
        };
        let ty::Adt(adt_def, args) = *inner.kind() else {
            return false;
        };
        let krate = cx.tcx.crate_name(adt_def.did().krate);
        if krate.as_str() == "milp_core"
            && def_path_segments(cx, adt_def.did()) == ["invariant", "Error"]
        {
            return true;
        }
        visited.insert(cx.tcx.def_path_hash(adt_def.did()))
            && adt_def.all_fields().any(|field| {
                let field_ty = cx
                    .tcx
                    .type_of(field.did)
                    .instantiate(cx.tcx, args)
                    .skip_normalization();
                contains_invariant(cx, field_ty, visited)
            })
    })
}

fn is_invariant_result<'tcx>(cx: &LateContext<'tcx>, ty: Ty<'tcx>) -> bool {
    let ty::Adt(adt_def, args) = *ty.peel_refs().kind() else {
        return false;
    };
    is_diagnostic_adt(cx, adt_def, sym::Result)
        && contains_invariant(cx, args.type_at(1), &mut BTreeSet::new())
}

fn is_exempt(cx: &LateContext<'_>, span: Span, hir_id: HirId) -> bool {
    span.in_external_macro(cx.tcx.sess.source_map())
        || span.from_expansion()
        || is_in_test_code(cx, hir_id)
}

impl<'tcx> LateLintPass<'tcx> for SwallowedInvariantError {
    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) {
        match expr.kind {
            ExprKind::MethodCall(seg, receiver, _args, _span) => {
                let method = seg.ident.name.as_str();
                if !SWALLOW_METHODS.contains(&method) || is_exempt(cx, expr.span, expr.hir_id) {
                    return;
                }
                let recv_ty = cx.typeck_results().expr_ty(receiver);
                if is_invariant_result(cx, recv_ty) {
                    emit_hir_lint(
                        cx,
                        SWALLOWED_INVARIANT_ERROR,
                        expr.span,
                        format!("`.{method}()` swallows an invariant error in `{recv_ty}`"),
                        Some("propagate the error with `?` or handle it explicitly".into()),
                    );
                }
            }
            ExprKind::Let(let_expr) => {
                if !is_enforced_crate(cx)
                    || is_exempt(cx, expr.span, expr.hir_id)
                    || !is_result_ok_pat(cx, let_expr.pat)
                {
                    return;
                }
                let init_ty = cx.typeck_results().expr_ty(let_expr.init);
                if is_invariant_result(cx, init_ty) {
                    emit_hir_lint(
                        cx,
                        SWALLOWED_INVARIANT_ERROR,
                        expr.span,
                        format!("`let Ok(...)` swallows an invariant error in `{init_ty}`"),
                        Some("propagate the error with `?` or handle it explicitly".into()),
                    );
                }
            }
            _ => {}
        }
    }

    fn check_stmt(&mut self, cx: &LateContext<'tcx>, stmt: &'tcx Stmt<'tcx>) {
        let (init, label) = match stmt.kind {
            StmtKind::Let(local) if matches!(local.pat.kind, PatKind::Wild) => {
                (local.init, "`let _ = ...`")
            }
            StmtKind::Semi(expr) => match expr.kind {
                ExprKind::Assign(lhs, rhs, _)
                    if cx
                        .tcx
                        .sess
                        .source_map()
                        .span_to_snippet(lhs.span)
                        .is_ok_and(|src| src.trim() == "_") =>
                {
                    (Some(rhs), "`_ = ...`")
                }
                _ => return,
            },
            _ => return,
        };
        if is_exempt(cx, stmt.span, stmt.hir_id) {
            return;
        }
        let Some(init) = init else {
            return;
        };
        let init_ty = cx.typeck_results().expr_ty(init);
        if is_invariant_result(cx, init_ty) {
            emit_hir_lint(
                cx,
                SWALLOWED_INVARIANT_ERROR,
                stmt.span,
                format!("{label} swallows an invariant error in `{init_ty}`"),
                Some("propagate the error with `?` or handle it explicitly".into()),
            );
        }
    }
}
