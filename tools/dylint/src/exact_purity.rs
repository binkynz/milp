use rustc_ast::LitKind;
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::LOCAL_CRATE;
use rustc_hir::{
    AssignOpKind, BinOpKind, Expr, ExprKind, HirId, ImplItem, ImplItemKind, Item, ItemKind,
    TraitItem, TraitItemKind, UnOp,
};
use rustc_lint::{LateContext, LateLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_span::Span;

use crate::util::{def_path_segments, emit_hir_lint, is_in_test_code};

declare_lint! {
    /// Rejects raw float literals, `to_f64` definitions/calls, and floating-point arithmetic inside
    /// `milp_exact` outside allowlisted IEEE-754 codec modules (`dyadic`, `wide`).
    pub EXACT_CRATE_PURITY,
    Deny,
    "floating-point literal, arithmetic, or `to_f64` outside IEEE-754 codec modules in `milp_exact`"
}

declare_lint_pass!(ExactCratePurity => [EXACT_CRATE_PURITY]);

const CODEC_MODULES: &[&str] = &["dyadic", "wide"];
const EXACT_HELP: &str =
    "keep IEEE-754 conversions confined to `milp_exact::dyadic` or `milp_exact::wide`";

fn is_milp_exact(cx: &LateContext<'_>) -> bool {
    cx.tcx.crate_name(LOCAL_CRATE).as_str() == "milp_exact"
}

fn is_in_codec_module(cx: &LateContext<'_>, hir_id: HirId) -> bool {
    let mod_id = cx.tcx.parent_module(hir_id).to_def_id();
    def_path_segments(cx, mod_id)
        .first()
        .is_some_and(|seg| CODEC_MODULES.contains(&seg.as_str()))
}

fn is_exempt(cx: &LateContext<'_>, span: Span, hir_id: HirId) -> bool {
    !is_milp_exact(cx)
        || span.from_expansion()
        || is_in_test_code(cx, hir_id)
        || is_in_codec_module(cx, hir_id)
}

fn is_float_arith_op(op: BinOpKind) -> bool {
    matches!(
        op,
        BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div | BinOpKind::Rem
    )
}

fn is_float_assign_op(op: AssignOpKind) -> bool {
    matches!(
        op,
        AssignOpKind::AddAssign
            | AssignOpKind::SubAssign
            | AssignOpKind::MulAssign
            | AssignOpKind::DivAssign
            | AssignOpKind::RemAssign
    )
}

impl<'tcx> LateLintPass<'tcx> for ExactCratePurity {
    fn check_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx Item<'tcx>) {
        let ItemKind::Fn { ident, .. } = item.kind else {
            return;
        };
        if ident.name.as_str() == "to_f64" && !is_exempt(cx, item.span, item.hir_id()) {
            emit_hir_lint(
                cx,
                EXACT_CRATE_PURITY,
                ident.span,
                "`to_f64` must not be defined outside `dyadic` or `wide` in `milp_exact`",
                Some(EXACT_HELP.into()),
            );
        }
    }

    fn check_impl_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx ImplItem<'tcx>) {
        if matches!(item.kind, ImplItemKind::Fn(..))
            && item.ident.name.as_str() == "to_f64"
            && !is_exempt(cx, item.span, item.hir_id())
        {
            emit_hir_lint(
                cx,
                EXACT_CRATE_PURITY,
                item.ident.span,
                "`to_f64` must not be defined outside `dyadic` or `wide` in `milp_exact`",
                Some(EXACT_HELP.into()),
            );
        }
    }

    fn check_trait_item(&mut self, cx: &LateContext<'tcx>, item: &'tcx TraitItem<'tcx>) {
        if matches!(item.kind, TraitItemKind::Fn(..))
            && item.ident.name.as_str() == "to_f64"
            && !is_exempt(cx, item.span, item.hir_id())
        {
            emit_hir_lint(
                cx,
                EXACT_CRATE_PURITY,
                item.ident.span,
                "`to_f64` must not be defined outside `dyadic` or `wide` in `milp_exact`",
                Some(EXACT_HELP.into()),
            );
        }
    }

    fn check_expr(&mut self, cx: &LateContext<'tcx>, expr: &'tcx Expr<'tcx>) {
        if is_exempt(cx, expr.span, expr.hir_id) {
            return;
        }
        match expr.kind {
            ExprKind::Lit(lit) if matches!(lit.node, LitKind::Float(..)) => {
                emit_hir_lint(
                    cx,
                    EXACT_CRATE_PURITY,
                    expr.span,
                    "raw floating-point literal is not allowed outside `dyadic` or `wide` in `milp_exact`",
                    Some(EXACT_HELP.into()),
                );
            }
            ExprKind::MethodCall(seg, ..) if seg.ident.name.as_str() == "to_f64" => {
                emit_hir_lint(
                    cx,
                    EXACT_CRATE_PURITY,
                    expr.span,
                    "calling `to_f64` is not allowed outside `dyadic` or `wide` in `milp_exact`",
                    Some(EXACT_HELP.into()),
                );
            }
            ExprKind::Path(qpath) => {
                if let Res::Def(DefKind::Fn | DefKind::AssocFn, def_id) =
                    cx.qpath_res(&qpath, expr.hir_id)
                    && cx.tcx.item_name(def_id).as_str() == "to_f64"
                {
                    emit_hir_lint(
                        cx,
                        EXACT_CRATE_PURITY,
                        expr.span,
                        "referencing `to_f64` is not allowed outside `dyadic` or `wide` in `milp_exact`",
                        Some(EXACT_HELP.into()),
                    );
                }
            }
            ExprKind::Binary(op, lhs, rhs) if is_float_arith_op(op.node) => {
                let typeck = cx.typeck_results();
                if typeck.expr_ty(lhs).peel_refs().is_floating_point()
                    || typeck.expr_ty(rhs).peel_refs().is_floating_point()
                {
                    emit_hir_lint(
                        cx,
                        EXACT_CRATE_PURITY,
                        expr.span,
                        "floating-point arithmetic is not allowed outside `dyadic` or `wide` in `milp_exact`",
                        Some(EXACT_HELP.into()),
                    );
                }
            }
            ExprKind::AssignOp(op, lhs, rhs) if is_float_assign_op(op.node) => {
                let typeck = cx.typeck_results();
                if typeck.expr_ty(lhs).peel_refs().is_floating_point()
                    || typeck.expr_ty(rhs).peel_refs().is_floating_point()
                {
                    emit_hir_lint(
                        cx,
                        EXACT_CRATE_PURITY,
                        expr.span,
                        "floating-point arithmetic is not allowed outside `dyadic` or `wide` in `milp_exact`",
                        Some(EXACT_HELP.into()),
                    );
                }
            }
            ExprKind::Unary(UnOp::Neg, operand)
                if !matches!(operand.kind, ExprKind::Lit(_))
                    && cx
                        .typeck_results()
                        .expr_ty(operand)
                        .peel_refs()
                        .is_floating_point() =>
            {
                emit_hir_lint(
                    cx,
                    EXACT_CRATE_PURITY,
                    expr.span,
                    "floating-point arithmetic is not allowed outside `dyadic` or `wide` in `milp_exact`",
                    Some(EXACT_HELP.into()),
                );
            }
            _ => {}
        }
    }
}
