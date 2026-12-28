use rustc_ast as ast;
use rustc_ast::visit::{self, Visitor};
use rustc_lint::{EarlyContext, EarlyLintPass};
use rustc_lint_defs::{declare_lint, declare_lint_pass};
use rustc_span::Span;

use crate::util::{ast_has_cfg_test, ast_has_test_attr, emit_ast_lint};

declare_lint! {
    /// Rejects `#[cfg(test)]` attributes on struct fields, enum variants, or statements/expressions in non-test functions.
    pub CFG_TEST_IN_PROD,
    Deny,
    "`#[cfg(test)]` on struct field, enum variant, or statement/expression in production code"
}

declare_lint_pass!(CfgTestInProd => [CFG_TEST_IN_PROD]);

const TYPE_HELP: &str = "keep production types identical in test and non-test profiles";
const LOGIC_HELP: &str = "move test-only logic into a `#[cfg(test)] mod` or `#[cfg(test)] fn`";

struct CfgTestWalker<'a, 'cx> {
    cx: &'a EarlyContext<'cx>,
    in_test_mod: bool,
    in_test_fn: bool,
}

impl CfgTestWalker<'_, '_> {
    /// Reports a `#[cfg(test)]` in `attrs` unless it or the node carrying it comes from a macro.
    fn report(&self, attrs: &[ast::Attribute], node_span: Span, message: &str, help: &str) {
        if let Some(attr_span) = ast_has_cfg_test(attrs)
            && !attr_span.from_expansion()
            && !node_span.from_expansion()
        {
            emit_ast_lint(
                self.cx,
                CFG_TEST_IN_PROD,
                attr_span,
                message,
                Some(help.into()),
            );
        }
    }

    fn check_struct_fields(&self, fields: &[ast::FieldDef]) {
        if self.in_test_mod {
            return;
        }
        for field in fields {
            self.report(
                &field.attrs,
                field.span,
                "`#[cfg(test)]` is not allowed on a production struct field",
                TYPE_HELP,
            );
        }
    }

    fn visit_item_inner(&mut self, item: &ast::Item) {
        let prev_mod = self.in_test_mod;
        let prev_fn = self.in_test_fn;

        match &item.kind {
            ast::ItemKind::Mod(..) => {
                if ast_has_cfg_test(&item.attrs).is_some() {
                    self.in_test_mod = true;
                }
            }
            ast::ItemKind::Fn(..) => {
                if ast_has_cfg_test(&item.attrs).is_some() || ast_has_test_attr(&item.attrs) {
                    self.in_test_fn = true;
                }
            }
            ast::ItemKind::Struct(_, _, vd) => self.check_struct_fields(vd.fields()),
            ast::ItemKind::Enum(_, _, enum_def) if !self.in_test_mod => {
                for variant in &enum_def.variants {
                    self.report(
                        &variant.attrs,
                        variant.span,
                        "`#[cfg(test)]` is not allowed on a production enum variant",
                        TYPE_HELP,
                    );
                    self.check_struct_fields(variant.data.fields());
                }
            }
            _ => {}
        }
        visit::walk_item(self, item);

        self.in_test_mod = prev_mod;
        self.in_test_fn = prev_fn;
    }
}

impl<'ast> Visitor<'ast> for CfgTestWalker<'_, '_> {
    fn visit_item(&mut self, item: &'ast ast::Item) {
        self.visit_item_inner(item);
    }

    fn visit_assoc_item(&mut self, item: &'ast ast::AssocItem, ctxt: ast::visit::AssocCtxt) {
        let prev_fn = self.in_test_fn;
        if matches!(item.kind, ast::AssocItemKind::Fn(..))
            && (ast_has_cfg_test(&item.attrs).is_some() || ast_has_test_attr(&item.attrs))
        {
            self.in_test_fn = true;
        }
        visit::walk_assoc_item(self, item, ctxt);
        self.in_test_fn = prev_fn;
    }

    fn visit_stmt(&mut self, stmt: &'ast ast::Stmt) {
        if !self.in_test_mod && !self.in_test_fn {
            let attrs: &[ast::Attribute] = match &stmt.kind {
                ast::StmtKind::Let(local) => &local.attrs,
                ast::StmtKind::MacCall(mac_stmt) => &mac_stmt.attrs,
                // `Expr`, `Semi`, and `Item` are checked in `visit_expr` / `visit_item`.
                _ => &[],
            };
            self.report(
                attrs,
                stmt.span,
                "`#[cfg(test)]` is not allowed on a statement inside a non-test function",
                LOGIC_HELP,
            );
        }
        visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'ast ast::Expr) {
        if !self.in_test_mod && !self.in_test_fn {
            self.report(
                &expr.attrs,
                expr.span,
                "`#[cfg(test)]` is not allowed on an expression inside a non-test function",
                LOGIC_HELP,
            );
        }
        visit::walk_expr(self, expr);
    }
}

impl EarlyLintPass for CfgTestInProd {
    fn check_crate(&mut self, cx: &EarlyContext<'_>, krate: &ast::Crate) {
        let mut walker = CfgTestWalker {
            cx,
            in_test_mod: false,
            in_test_fn: false,
        };
        visit::walk_crate(&mut walker, krate);
    }
}
